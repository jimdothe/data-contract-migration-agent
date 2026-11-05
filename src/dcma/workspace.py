"""Trusted project registration and allowlisted dbt artifact access.

This module deliberately does not import benchmark labels, evaluator, or oracle.
"""

from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from sqlglot import exp

from dcma.adapters import Database, sha256_file
from dcma.contracts import ChangeRequest, Evidence
from dcma.deadlines import deadline_options, remaining_seconds

ROOT = Path(__file__).resolve().parents[2]
MAX_ARTIFACT_BYTES = 32 * 1024 * 1024


def read_json(path: Path) -> dict:
    if path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise ValueError("Artifact exceeds 32 MiB limit")
    return json.loads(path.read_text())


@dataclass
class Project:
    project_id: str
    root: Path
    manifest_path: Path
    catalog_path: Path
    database: Database
    dialect: str = "duckdb"
    model_names: list[str] | None = None
    input_recipe_sha256: str | None = None
    allow_lossless_integer_widening: bool = True

    def __post_init__(self) -> None:
        if type(self.allow_lossless_integer_widening) is not bool:
            raise ValueError("allow_lossless_integer_widening must be a boolean")

    @classmethod
    def benchmark(cls, project_id: str) -> Project:
        if project_id not in ("tpch001", "mrr001"):
            raise ValueError("Unknown built-in project; register it in a server config")
        root = ROOT / ".data/baselines" / project_id
        return cls(
            project_id,
            root,
            root / "target/manifest.json",
            root / "target/catalog.json",
            Database(
                "duckdb://"
                + str(root / ("tpch.duckdb" if project_id == "tpch001" else "mrr.duckdb"))
            ),
        )


def load_projects(config: Path | None = None) -> dict[str, Project]:
    if config is None:
        return {name: Project.benchmark(name) for name in ("tpch001", "mrr001")}
    raw = read_json(config)
    projects = {}
    for item in raw["projects"]:
        project_id = item["id"]
        if project_id in projects:
            raise ValueError("Duplicate project ID")
        allow_widening = item.get("allow_lossless_integer_widening", True)
        if type(allow_widening) is not bool:
            raise ValueError("allow_lossless_integer_widening must be a JSON boolean")
        # Connections are server-side secrets, never sent by the browser or model.
        connection = os.environ.get(item["connection_env"], "")
        if not connection:
            raise ValueError(f"Missing connection environment variable: {item['connection_env']}")
        root = Path(item["project_root"]).resolve(strict=True)
        projects[project_id] = Project(
            project_id,
            root,
            root / item.get("manifest", "target/manifest.json"),
            root / item.get("catalog", "target/catalog.json"),
            Database(connection),
            item.get("dialect", "duckdb"),
            item.get("models"),
            allow_lossless_integer_widening=allow_widening,
        )
    return projects


class Workspace:
    def __init__(
        self, project: Project, *, metadata_only: bool = False, deadline: float | None = None
    ):
        self.project = project
        self.deadline = deadline
        self.metadata_only = metadata_only
        self.manifest_hash = sha256_file(project.manifest_path, **deadline_options(deadline))
        self.catalog_hash = sha256_file(project.catalog_path, **deadline_options(deadline))
        self.manifest = read_json(project.manifest_path)
        self.catalog = read_json(project.catalog_path)
        self.validate_artifacts()
        self.nodes = {
            uid: node
            for uid, node in self.manifest["nodes"].items()
            if node.get("resource_type") == "model"
            and (project.model_names is None or node["name"] in project.model_names)
        }
        if not self.nodes or len({n["name"] for n in self.nodes.values()}) != len(self.nodes):
            raise ValueError("Select a nonempty model scope with unique model names")
        all_models = {
            uid
            for uid, node in self.manifest["nodes"].items()
            if node.get("resource_type") == "model"
        }
        for node in self.nodes.values():
            omitted = (
                set(node.get("depends_on", {}).get("nodes", [])) & all_models - self.nodes.keys()
            )
            if omitted:
                raise ValueError(
                    "Selected scope must include every ancestor model; omitted intermediates cannot be assumed independent"
                )
        self.sources = self.manifest.get("sources", {})
        self.models = {node["name"]: uid for uid, node in self.nodes.items()}
        # Browsing registered metadata must not scan a multi-terabyte database.
        # Such workspaces cannot produce assessments or snapshot-bound proofs.
        self.database_hash = (
            None
            if metadata_only
            else project.database.fingerprint(
                {
                    "manifest": self.manifest_hash,
                    "catalog": self.catalog_hash,
                },
                **deadline_options(deadline),
            )
        )
        # Only manifest-declared model files are addressable by inspection tools.
        self.files = {node["original_file_path"] for node in self.nodes.values()}
        self.model_source_hashes = {}
        self.schema = self._schema()
        self.check_deadline()

    def bind_deadline(self, deadline: float) -> None:
        """Share an investigation budget; a later caller cannot extend it."""
        remaining_seconds(deadline)
        self.deadline = min(self.deadline, deadline) if self.deadline is not None else deadline
        self.check_deadline()

    def check_deadline(self, deadline: float | None = None) -> float | None:
        active = self.deadline
        if deadline is not None:
            remaining_seconds(deadline)
            active = min(active, deadline) if active is not None else deadline
        remaining_seconds(active)
        return active

    def validate_artifacts(self, *, deadline: float | None = None) -> None:
        """Reject artifact changes instead of combining evidence from snapshots."""
        deadline = self.check_deadline(deadline)
        if (
            sha256_file(self.project.manifest_path, **deadline_options(deadline))
            != self.manifest_hash
        ):
            raise ValueError(
                "dbt manifest changed during investigation; retry against stable artifacts"
            )
        if (
            sha256_file(self.project.catalog_path, **deadline_options(deadline))
            != self.catalog_hash
        ):
            raise ValueError(
                "dbt catalog changed during investigation; retry against stable artifacts"
            )

    def validate_snapshot(self, *, deadline: float | None = None) -> None:
        """Recheck registered evidence and immutable local database provenance.

        PostgreSQL cannot be content-fingerprinted; its separate source-schema
        recheck and explicit assessment limitation do not imply snapshot isolation.
        """
        deadline = self.check_deadline(deadline)
        if self.metadata_only:
            raise ValueError("Metadata-only workspace cannot establish assessment provenance")
        self.validate_artifacts(**deadline_options(deadline))
        for model in self.models:
            self.read_model(model)
        if (
            self.project.database.path
            and self.project.database.fingerprint({}, **deadline_options(deadline))
            != self.database_hash
        ):
            raise ValueError(
                "Database changed during investigation; retry against a stable snapshot"
            )

    def _schema(self) -> dict:
        schema = {}
        for group in ("nodes", "sources"):
            for uid, item in self.catalog.get(group, {}).items():
                node = self.nodes.get(uid) or self.sources.get(uid)
                if not node:
                    continue
                metadata = item["metadata"]
                db = metadata.get("database") or node.get("database") or ""
                namespace = metadata.get("schema") or node["schema"]
                name = metadata.get("name") or node.get("alias", node["name"])
                columns = {c["name"]: c["type"] for c in item["columns"].values()}
                schema.setdefault(db, {}).setdefault(namespace, {})[name] = columns
        return schema

    def source(self, request: ChangeRequest) -> tuple[str, dict]:
        matches = [
            (uid, node)
            for uid, node in self.sources.items()
            if node["schema"] == request.schema_name
            and node.get("identifier", node["name"]) == request.table
        ]
        if len(matches) != 1:
            raise ValueError("Source must match exactly one dbt source declaration")
        return matches[0]

    def validate_source(self, request: ChangeRequest, *, deadline: float | None = None) -> dict:
        deadline = self.check_deadline(deadline)
        if request.project_id != self.project.project_id:
            raise ValueError("Request belongs to another project")
        uid, _node = self.source(request)
        columns = self.project.database.columns(
            request.schema_name, request.table, **deadline_options(deadline)
        )
        column = next((c for c in columns if c["name"] == request.column), None)
        if not column:
            raise ValueError("Source column does not exist")
        if request.kind == "rename" and any(
            item["name"].lower() == request.new_name.lower() for item in columns
        ):
            raise ValueError("Proposed rename collides with an existing source column")
        cached = self.catalog.get("sources", {}).get(uid, {}).get("columns", {})
        expected = {c["name"] for c in cached.values()}
        if expected != {c["name"] for c in columns}:
            raise ValueError("dbt catalog and live source columns differ; regenerate artifacts")
        cached_types = {c["name"]: c["type"] for c in cached.values()}
        for current in columns:
            old_type = exp.DataType.build(
                cached_types[current["name"]], dialect=self.project.dialect
            ).sql()
            live_type = exp.DataType.build(current["type"], dialect=self.project.dialect).sql()
            if old_type != live_type:
                raise ValueError("dbt catalog and live source types differ; regenerate artifacts")
        return {
            "source_id": uid,
            "column": column,
            "columns": columns,
            "metadata_check": "Source column names and types match dbt catalog; live nullability inspected.",
        }

    def paths(self, request: ChangeRequest) -> dict[str, list[str]]:
        uid, _ = self.source(request)
        visited = {uid: [uid]}
        queue = deque([uid])
        while queue:
            parent = queue.popleft()
            for child in self.manifest.get("child_map", {}).get(parent, []):
                if child in self.nodes and child not in visited:
                    visited[child] = visited[parent] + [child]
                    queue.append(child)
        return {name: visited.get(uid, []) for name, uid in self.models.items()}

    def read_model(self, name: str) -> dict:
        self.check_deadline()
        node = self.nodes[self.models[name]]
        relative = node["original_file_path"]
        path = (self.project.root / relative).resolve(strict=True)
        if relative not in self.files or not path.is_relative_to(self.project.root.resolve()):
            raise ValueError("Model path escapes registered project root")
        if path.stat().st_size > 256 * 1024:
            raise ValueError("Model SQL exceeds 256 KiB limit")
        text = path.read_text()
        if not text.strip():
            raise ValueError("Empty SQL model")
        raw_code = node.get("raw_code", node.get("raw_sql"))
        if raw_code is None or text.strip() != raw_code.strip():
            raise ValueError(
                "Model SQL differs from dbt manifest; recompile the project before investigating"
            )
        text_hash = sha256(text.encode("utf-8")).hexdigest()
        if name in self.model_source_hashes and self.model_source_hashes[name] != text_hash:
            raise ValueError(
                "Model source changed during investigation; retry against stable files"
            )
        self.model_source_hashes[name] = text_hash
        return {
            "model": name,
            "unique_id": node["unique_id"],
            "path": relative,
            "sql": text,
            "compiled_sql": node.get("compiled_code", ""),
            "numbered_sql": "\n".join(
                f"{i}: {line}" for i, line in enumerate(text.splitlines(), 1)
            ),
            "citation_ids": [
                f"{name}:L{i}" for i, line in enumerate(text.splitlines(), 1) if line.strip()
            ],
        }

    def citation(self, citation_id: str) -> Evidence:
        try:
            model, line = citation_id.rsplit(":L", 1)
            number = int(line)
        except (ValueError, AttributeError):
            raise ValueError("Citation ID must be model_name:L<number>") from None
        if model not in self.models:
            raise ValueError("Citation references an unknown model")
        file = self.read_model(model)
        lines = file["sql"].splitlines()
        if number < 1 or number > len(lines) or not lines[number - 1].strip():
            raise ValueError("Citation ID does not identify a nonempty source line")
        return Evidence(
            path=file["path"], start_line=number, end_line=number, quote=lines[number - 1]
        )

    def evidence(self, name: str, needle: str | None = None) -> Evidence:
        file = self.read_model(name)
        lines = file["sql"].splitlines()
        selected = next(
            (i for i, line in enumerate(lines) if needle and needle.lower() in line.lower()), None
        )
        if selected is None:
            selected = next(i for i, line in enumerate(lines) if line.strip())
        return Evidence(
            path=file["path"], start_line=selected + 1, end_line=selected + 1, quote=lines[selected]
        )

    def check_evidence(self, findings) -> None:
        for finding in findings:
            self.check_deadline()
            if finding.model not in self.models:
                raise ValueError("Unknown model in assessment")
            for citation in finding.evidence:
                if citation.path not in self.files:
                    raise ValueError("Citation file is not allowlisted")
                path = (self.project.root / citation.path).resolve(strict=True)
                if not path.is_relative_to(self.project.root.resolve()):
                    raise ValueError("Citation path escapes project")
                lines = path.read_text().splitlines()
                if citation.end_line > len(lines) or citation.quote not in "\n".join(
                    lines[citation.start_line - 1 : citation.end_line]
                ):
                    raise ValueError("Citation does not match source lines")
