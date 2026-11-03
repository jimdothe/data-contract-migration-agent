"""Pinned publisher schema semantics, never benchmark annotations or answers.

DDL is parsed as metadata and is NEVER executed. Runtime introspection remains
authoritative for identifiers, types and constraints. Publisher relationships
are separate hints, not newly asserted database constraints.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import re
from collections.abc import Collection, Mapping
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from dcma.nlq.dataset import read_lock, sha256

_SOURCE = "baseline_inference/schemas/sqlite.json"
_MAX_CATALOG_BYTES = 2_097_152
_MAX_DESCRIPTION = 240
_MAX_EXAMPLES = 2
_MAX_EXAMPLE_BYTES = 128


def _quote(name: str) -> str:
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError("Invalid metadata identifier")
    return '"' + name.replace('"', '""') + '"'


def _comment_metadata(comments: list[str] | None) -> dict:
    comment = " ".join(comments or []).strip()
    if not comment:
        return {}
    parts = re.split(r";?\s*example:\s*", comment, maxsplit=1, flags=re.IGNORECASE)
    description = parts[0].strip(" ;")
    result = {}
    if description:
        result["description"] = description[:_MAX_DESCRIPTION]
        if len(description) > _MAX_DESCRIPTION:
            result["description_truncated"] = True
    if len(parts) == 2:
        try:
            if len(parts[1].encode("utf-8")) > 4096:
                raise ValueError("Examples exceed metadata limit")
            examples = ast.literal_eval(parts[1])
            if not isinstance(examples, list):
                raise TypeError("Expected a literal example list")
            kept = []
            for value in examples:
                if not isinstance(value, (str, int, float, bool, type(None))):
                    continue
                if isinstance(value, float) and not math.isfinite(value):
                    continue
                if len(json.dumps(value, ensure_ascii=False).encode("utf-8")) > _MAX_EXAMPLE_BYTES:
                    continue
                if len(kept) < _MAX_EXAMPLES:
                    kept.append(value)
            if kept:
                result["examples"] = kept
            if len(kept) != len(examples):
                result["examples_truncated"] = True
        except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
            # Malformed examples are omitted, not executed or converted into invented values.
            result["examples_unavailable"] = True
    return result


def _parse_tables(ddl: str) -> dict:
    if not isinstance(ddl, str) or len(ddl.encode("utf-8")) > _MAX_CATALOG_BYTES:
        raise ValueError("Invalid publisher schema metadata")
    try:
        statements = [node for node in sqlglot.parse(ddl, read="sqlite") if node is not None]
    except (SqlglotError, RecursionError) as exc:
        raise ValueError("Publisher schema metadata could not be parsed") from exc
    tables = {}
    for statement in statements:
        if (
            not isinstance(statement, exp.Create)
            or statement.args.get("kind") != "TABLE"
            or not isinstance(statement.this, exp.Schema)
            or statement.args.get("expression") is not None
            or statement.args.get("properties") is not None
        ):
            raise ValueError("Only declarative CREATE TABLE metadata is accepted")
        table = statement.this.this
        if not isinstance(table, exp.Table) or table.db or table.catalog or not table.name:
            raise ValueError("Publisher table metadata must use local identifiers")
        if table.name in tables:
            raise ValueError("Duplicate publisher table metadata")
        columns, relationships = {}, []
        for node in statement.this.expressions:
            if isinstance(node, exp.ColumnDef):
                if not isinstance(node.this, exp.Identifier) or node.name in columns:
                    raise ValueError("Invalid publisher column metadata")
                columns[node.name] = _comment_metadata(node.comments)
            elif isinstance(node, exp.ForeignKey):
                reference = node.args.get("reference")
                target_schema = reference.this if isinstance(reference, exp.Reference) else None
                target = target_schema.this if isinstance(target_schema, exp.Schema) else None
                if (
                    not isinstance(target, exp.Table)
                    or target.db
                    or target.catalog
                    or not all(isinstance(value, exp.Identifier) for value in node.expressions)
                    or not all(
                        isinstance(value, exp.Identifier) for value in target_schema.expressions
                    )
                    or len(node.expressions) != len(target_schema.expressions)
                ):
                    raise ValueError("Invalid publisher relationship metadata")
                relationships.append(
                    {
                        "from_table": table.name,
                        "from_columns": [value.name for value in node.expressions],
                        "to_table": target.name,
                        "to_columns": [value.name for value in target_schema.expressions],
                    }
                )
            elif not isinstance(node, exp.PrimaryKey):
                raise TypeError("Unsupported publisher DDL metadata construct")
        tables[table.name] = {"columns": columns, "relationships": relationships}
    if not tables:
        raise ValueError("Publisher catalog contains no tables")
    return tables


class PublishedCatalog:
    """Bounded original column documentation loaded only from the pinned schema file."""

    def __init__(self, tables: dict, provenance: dict):
        self._tables = copy.deepcopy(tables)
        self._provenance = dict(provenance)

    @classmethod
    def from_bird(cls, root: Path, database_id: str) -> PublishedCatalog:
        lock = read_lock()
        if database_id not in lock["database_source"]["images"]:
            raise ValueError("Database is not in the pinned metadata release")
        root = Path(root).resolve(strict=True)
        path = root / "upstream" / _SOURCE
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError("Publisher metadata must be a regular file inside its cache root")
        if resolved.stat().st_size > _MAX_CATALOG_BYTES:
            raise ValueError("Publisher metadata exceeds its byte limit")
        with resolved.open("rb") as stream:
            snapshot = stream.read(_MAX_CATALOG_BYTES + 1)
        if len(snapshot) > _MAX_CATALOG_BYTES:
            raise ValueError("Publisher metadata exceeds its byte limit")
        digest = hashlib.sha256(snapshot).hexdigest()
        if digest != lock["files"][_SOURCE]:
            raise ValueError("Publisher schema metadata integrity failure")
        catalog = json.loads(snapshot)
        if not isinstance(catalog, dict) or not isinstance(catalog.get(database_id), str):
            raise TypeError("Publisher schema metadata is missing the selected database")
        return cls(
            _parse_tables(catalog[database_id]),
            {
                "dataset": lock["dataset"],
                "source": _SOURCE,
                "revision": lock["revision"],
                "sha256": digest,
                "database_id": database_id,
            },
        )

    @property
    def provenance(self) -> dict:
        return dict(self._provenance)

    def verify_database(self, path: Path) -> None:
        """Bind publisher-only semantics to the exact published database snapshot.

        A matching registry ID or set of column names is not enough: unrelated
        customer databases must not silently inherit BIRD column descriptions.
        This reads only the registered database bytes and source lock, never
        questions or reference answers. Copies at other local paths are allowed.
        """
        lock = read_lock()
        database_id = self._provenance.get("database_id")
        record = lock["database_source"]["images"].get(database_id, {})
        expected = record.get("database_sha256")
        if (
            self._provenance.get("revision") != lock["revision"]
            or self._provenance.get("sha256") != lock["files"][_SOURCE]
            or not isinstance(expected, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected)
        ):
            raise ValueError("Published catalog does not identify a pinned database snapshot")
        path = Path(path)
        if not path.is_file() or sha256(path) != expected:
            raise ValueError("Published grounding requires the exact original database snapshot")

    def enrich(
        self, schema: dict, *, runtime_identifiers: Mapping[str, Collection[str]] | None = None
    ) -> dict:
        """Augment only existing columns; no publisher-only names become runtime objects.

        The database adapter supplies independently inspected identifiers for
        relationship targets. Without them only the supplied table is verified,
        so cross-table hints are intentionally omitted.
        """
        result = copy.deepcopy(schema)
        table_name = result.get("table")
        published = self._tables.get(table_name)
        if published is None:
            return result
        actual_columns = {column["name"] for column in result["columns"]}
        matched = False
        for column in result["columns"]:
            if column["name"] in published["columns"]:
                matched = True
                column.update(copy.deepcopy(published["columns"][column["name"]]))
        verified = dict(runtime_identifiers or {})
        verified[table_name] = actual_columns
        hints = [
            copy.deepcopy(hint)
            for hint in published["relationships"]
            if set(hint["from_columns"]) <= actual_columns
            and hint["to_table"] in verified
            and set(hint["to_columns"]) <= set(verified[hint["to_table"]])
        ]
        if hints:
            result["published_join_hints"] = hints
        if matched or hints:
            result["provenance"] = self.provenance
        return result


def compact_schema(schema: dict) -> dict:
    """Serialize runtime DDL plus optional semantics; the DDL is display-only."""
    table = schema["table"]
    columns, definitions, primary_keys = [], [], []
    for column in schema["columns"]:
        name, data_type = column["name"], column.get("type") or ""
        definition = _quote(name) + (" " + data_type if data_type else "")
        if column.get("nullable") is False:
            definition += " NOT NULL"
        if column.get("default") is not None:
            definition += " DEFAULT " + str(column["default"])
        definitions.append(definition)
        if column.get("primary_key_position"):
            primary_keys.append((column["primary_key_position"], name))
        compact_column = {"name": name, "type": data_type}
        if column.get("hidden"):
            compact_column["hidden_kind"] = column["hidden"]
        for key in (
            "description",
            "examples",
            "description_truncated",
            "examples_truncated",
            "examples_unavailable",
        ):
            if key in column:
                compact_column[key] = copy.deepcopy(column[key])
        columns.append(compact_column)
    if primary_keys:
        definitions.append(
            "PRIMARY KEY (" + ", ".join(_quote(name) for _, name in sorted(primary_keys)) + ")"
        )
    grouped = {}
    for key in schema.get("foreign_keys", []):
        grouped.setdefault(key["id"], []).append(key)
    for group in grouped.values():
        group = sorted(group, key=lambda key: key["sequence"])
        first = group[0]
        definition = (
            "FOREIGN KEY ("
            + ", ".join(_quote(key["from"]) for key in group)
            + ") REFERENCES "
            + _quote(first["table"])
        )
        targets = [key["to"] for key in group]
        if all(target is not None for target in targets):
            definition += " (" + ", ".join(_quote(target) for target in targets) + ")"
        elif any(target is not None for target in targets):
            raise ValueError("Inconsistent runtime foreign-key target columns")
        for field, keyword in (("on_update", "UPDATE"), ("on_delete", "DELETE")):
            action = first.get(field, "NO ACTION")
            if action != "NO ACTION":
                if action not in {"CASCADE", "RESTRICT", "SET NULL", "SET DEFAULT"}:
                    raise ValueError("Unsupported runtime foreign-key action")
                definition += f" ON {keyword} {action}"
        definitions.append(definition)
    result = {
        "table": table,
        "ddl": "CREATE TABLE " + _quote(table) + " (\n  " + ",\n  ".join(definitions) + "\n);",
        "columns": columns,
    }
    if any(column.get("hidden_kind") for column in columns):
        result["ddl_note"] = (
            "Display-only runtime summary; hidden/generated columns are marked, but their "
            "generation expressions are not reconstructed."
        )
    for key in ("published_join_hints", "provenance"):
        if key in schema:
            result[key] = copy.deepcopy(schema[key])
    return result
