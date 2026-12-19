"""Apache Iceberg table-format rules: schema evolution checks and Hive migration readiness.

This module reads table metadata only. It never writes Iceberg metadata, registers
files, or runs a migration. Two questions are answered here:

1. Would the Iceberg table itself accept a proposed rename, type or nullability
   change, and would it stay a metadata-only change? Downstream dbt impact is still
   assessed separately by the existing lineage engine.
2. Can a Hive Metastore table be moved to Iceberg in place, or does it need a data
   rewrite, and which column types change on the way?

Rules follow the Iceberg table spec for format versions 1 and 2. Additional
format-version-3 promotions are not evaluated and return ``unknown``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlglot import exp

from dcma.contracts import ChangeRequest

MAX_METADATA_BYTES = 32 * 1024 * 1024
SUPPORTED_FORMAT_VERSIONS = (1, 2)

TableChange = Literal["no_op", "metadata_only", "rejected", "unknown"]
Gate = Literal["block", "review_required", "within_scope_compatible"]

_DECIMAL = re.compile(r"^decimal\(\s*(\d+)\s*,\s*(\d+)\s*\)$")


# ---------------------------------------------------------------------------
# Iceberg table metadata
# ---------------------------------------------------------------------------


class IcebergField(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    field_id: int
    name: str
    type: str  # primitive type string, or "struct" / "list" / "map" for nested types
    required: bool


class IcebergTable(BaseModel):
    """The parts of Iceberg table metadata that schema-evolution checks need."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    format_version: int
    table_uuid: str | None = None
    fields: list[IcebergField]
    identifier_field_ids: list[int] = Field(default_factory=list)
    partition_source_ids: list[int] = Field(default_factory=list)
    sort_source_ids: list[int] = Field(default_factory=list)

    def field(self, name: str) -> IcebergField | None:
        return next((f for f in self.fields if f.name == name), None)


def _field_type(value) -> str:
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, dict) and value.get("type") in ("struct", "list", "map"):
        return value["type"]
    raise ValueError("Unsupported Iceberg field type in table metadata")


def parse_table_metadata(raw: dict) -> IcebergTable:
    """Parse an Iceberg ``vN.metadata.json`` document (spec field names)."""
    version = raw.get("format-version")
    if type(version) is not int:
        raise ValueError("Iceberg metadata requires an integer format-version")
    schemas = raw.get("schemas")
    if schemas:
        current = raw.get("current-schema-id")
        schema = next((s for s in schemas if s.get("schema-id") == current), None)
        if schema is None:
            raise ValueError("Iceberg metadata current-schema-id does not match a schema")
    elif version == 1 and isinstance(raw.get("schema"), dict):
        schema = raw["schema"]
    else:
        raise ValueError("Iceberg metadata has no current schema")
    fields = [
        IcebergField(
            field_id=item["id"],
            name=item["name"],
            type=_field_type(item["type"]),
            required=bool(item["required"]),
        )
        for item in schema.get("fields", [])
    ]
    if len({f.name for f in fields}) != len(fields):
        raise ValueError("Iceberg schema contains duplicate top-level field names")

    specs = raw.get("partition-specs")
    if specs:
        default = raw.get("default-spec-id")
        spec = next((s for s in specs if s.get("spec-id") == default), None)
        partition_fields = spec.get("fields", []) if spec else []
    else:
        partition_fields = raw.get("partition-spec", [])  # format version 1 legacy field
    orders = raw.get("sort-orders", [])
    order = next((o for o in orders if o.get("order-id") == raw.get("default-sort-order-id")), None)
    return IcebergTable(
        format_version=version,
        table_uuid=raw.get("table-uuid"),
        fields=fields,
        identifier_field_ids=list(schema.get("identifier-field-ids", [])),
        partition_source_ids=sorted({f["source-id"] for f in partition_fields}),
        sort_source_ids=sorted({f["source-id"] for f in (order or {}).get("fields", [])}),
    )


def load_table_metadata(path: Path) -> IcebergTable:
    if path.stat().st_size > MAX_METADATA_BYTES:
        raise ValueError("Iceberg metadata exceeds 32 MiB limit")
    return parse_table_metadata(json.loads(path.read_text()))


def load_catalog_table(catalog: str, identifier: str) -> IcebergTable:
    """Load current table metadata through a PyIceberg catalog (optional extra)."""
    try:
        from pyiceberg.catalog import load_catalog
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ValueError(
            "Install the iceberg extra to read a catalog: uv sync --extra iceberg"
        ) from exc
    table = load_catalog(catalog).load_table(identifier)
    raw = json.loads(table.metadata.model_dump_json(by_alias=True, exclude_none=True))
    return parse_table_metadata(raw)


# ---------------------------------------------------------------------------
# Type rules
# ---------------------------------------------------------------------------


def _decimal(value: str) -> tuple[int, int] | None:
    match = _DECIMAL.match(value)
    return (int(match[1]), int(match[2])) if match else None


def allowed_promotion(current: str, proposed: str) -> bool:
    """Type promotions the spec allows in format versions 1 and 2."""
    if (current, proposed) in {("int", "long"), ("float", "double")}:
        return True
    old, new = _decimal(current), _decimal(proposed)
    return bool(old and new and new[1] == old[1] and new[0] > old[0] and new[0] <= 38)


# Engine (dbt adapter) types that have one exact Iceberg equivalent.
_ENGINE_TO_ICEBERG = {
    exp.DataType.Type.INT: "int",
    exp.DataType.Type.BIGINT: "long",
    exp.DataType.Type.FLOAT: "float",
    exp.DataType.Type.DOUBLE: "double",
    exp.DataType.Type.BOOLEAN: "boolean",
    exp.DataType.Type.DATE: "date",
    exp.DataType.Type.TIME: "time",
    exp.DataType.Type.TIMESTAMP: "timestamp",
    exp.DataType.Type.TIMESTAMPNTZ: "timestamp",
    exp.DataType.Type.TIMESTAMPTZ: "timestamptz",
    exp.DataType.Type.UUID: "uuid",
    exp.DataType.Type.BINARY: "binary",
    exp.DataType.Type.VARBINARY: "binary",
    exp.DataType.Type.BLOB: "binary",
    exp.DataType.Type.TEXT: "string",
}
_STRING_TYPES = {exp.DataType.Type.VARCHAR, exp.DataType.Type.NVARCHAR, exp.DataType.Type.CHAR}


def engine_to_iceberg(value: str, dialect: str) -> tuple[str | None, str | None]:
    """Map an engine type to Iceberg, or return (None, reason) when it has no exact match."""
    try:
        datatype = exp.DataType.build(value, dialect=dialect)
    except Exception:  # noqa: BLE001 - unparseable types fail closed
        return None, f"Type {value!r} could not be parsed for dialect {dialect}."
    kind = datatype.this
    params = datatype.expressions
    if kind in _ENGINE_TO_ICEBERG:
        return _ENGINE_TO_ICEBERG[kind], None
    if kind in _STRING_TYPES:
        if params or kind == exp.DataType.Type.CHAR:
            return None, (
                "Iceberg string has no length or padding; a bounded or fixed-width "
                "character type would not be enforced by the table format."
            )
        return "string", None
    if kind == exp.DataType.Type.DECIMAL:
        if len(params) != 2:
            return None, "Decimal types need an explicit precision and scale for Iceberg."
        precision, scale = (int(p.this.this) for p in params)
        return f"decimal({precision},{scale})", None
    if kind in (exp.DataType.Type.TINYINT, exp.DataType.Type.SMALLINT):
        return None, "Iceberg has no tinyint or smallint; values are stored as int."
    return None, f"Engine type {datatype.sql()} has no exact Iceberg primitive equivalent."


# ---------------------------------------------------------------------------
# Schema-evolution gate for a proposed column change
# ---------------------------------------------------------------------------


_GATE: dict[TableChange, Gate] = {
    "no_op": "within_scope_compatible",
    "metadata_only": "within_scope_compatible",
    "rejected": "block",
    "unknown": "review_required",
}


def _result(table: IcebergTable, field: IcebergField, change: TableChange, reason: str, **extra):
    return {
        "check": "iceberg_schema_evolution",
        "format_version": table.format_version,
        "table_uuid": table.table_uuid,
        "field_id": field.field_id,
        "current_type": field.type,
        "current_required": field.required,
        "table_change": change,
        "data_files_rewritten": False if change in ("no_op", "metadata_only") else None,
        "gate": _GATE[change],
        "reason": reason,
        **extra,
        "scope": (
            "Iceberg table-format rules only. Downstream SQL that refers to the column by "
            "name is assessed separately by the dbt lineage review."
        ),
    }


def check_schema_evolution(
    request: ChangeRequest,
    table: IcebergTable,
    *,
    dialect: str = "duckdb",
    source_type: str | None = None,
) -> dict:
    """Decide whether Iceberg itself accepts the proposed change as metadata-only.

    ``source_type`` is the column type recorded in the dbt catalog. When given, it
    must correspond to the Iceberg field type, so a stale catalog or the wrong table
    cannot produce a confident answer.
    """
    field = table.field(request.column)
    if field is None:
        raise ValueError("Requested column is not a top-level field of the Iceberg table")
    if source_type is not None and field.type not in ("struct", "list", "map"):
        seen, _ = engine_to_iceberg(source_type, dialect)
        if seen != field.type:
            return _result(
                table,
                field,
                "unknown",
                f"The dbt catalog type {source_type} does not correspond to Iceberg type "
                f"{field.type}; refresh dbt artifacts or check that this is the right table.",
            )
    if table.format_version not in (*SUPPORTED_FORMAT_VERSIONS, 3):
        return _result(
            table, field, "unknown", f"Format version {table.format_version} is not evaluated."
        )
    is_identifier = field.field_id in table.identifier_field_ids
    in_partition = field.field_id in table.partition_source_ids
    in_sort = field.field_id in table.sort_source_ids

    if request.kind == "rename":
        if table.field(request.new_name) is not None:
            return _result(
                table, field, "rejected", "Another Iceberg field already uses the proposed name."
            )
        return _result(
            table,
            field,
            "metadata_only",
            "Iceberg tracks columns by field ID, so a rename updates table metadata only and "
            "existing data files stay readable. Partition and sort specs reference the field ID.",
        )

    if request.kind == "nullability":
        if request.nullable == (not field.required):
            return _result(
                table, field, "no_op", "The field already has the requested nullability."
            )
        if request.nullable:
            if is_identifier:
                return _result(
                    table,
                    field,
                    "rejected",
                    "Identifier fields must be required; drop the field from the identifier "
                    "set before making it optional.",
                )
            return _result(
                table, field, "metadata_only", "Making a required field optional is allowed."
            )
        return _result(
            table,
            field,
            "rejected",
            "Iceberg does not allow making an optional field required without forcing an "
            "incompatible change; existing data files may contain nulls.",
        )

    # Type change.
    if field.type in ("struct", "list", "map"):
        return _result(table, field, "unknown", "Nested type changes are not evaluated.")
    proposed, why = engine_to_iceberg(request.new_type, dialect)
    if proposed is None:
        return _result(table, field, "unknown", why, proposed_type=None)
    if proposed == field.type:
        return _result(
            table,
            field,
            "no_op",
            "The proposed type is already the field's Iceberg type.",
            proposed_type=proposed,
        )
    if allowed_promotion(field.type, proposed):
        if in_partition or in_sort:
            used = "partition" if in_partition else "sort"
            return _result(
                table,
                field,
                "unknown",
                f"The promotion is allowed, but the field is a {used} source; confirm the "
                "transform result is unchanged before treating it as metadata-only.",
                proposed_type=proposed,
            )
        return _result(
            table,
            field,
            "metadata_only",
            f"{field.type} to {proposed} is an allowed Iceberg type promotion; existing data "
            "files are read with the wider type.",
            proposed_type=proposed,
        )
    if table.format_version >= 3:
        return _result(
            table,
            field,
            "unknown",
            "Not a version 1/2 promotion, and format-version-3 promotions are not evaluated.",
            proposed_type=proposed,
        )
    return _result(
        table,
        field,
        "rejected",
        f"Iceberg does not allow promoting {field.type} to {proposed}. The change needs a new "
        "column and a data rewrite.",
        proposed_type=proposed,
    )


def combined_verdict(review_verdict: str, gate: str) -> str:
    """Return the stricter of the dbt review verdict and the table-format gate."""
    order = ["within_scope_compatible", "review_required", "block"]
    return order[max(order.index(review_verdict), order.index(gate))]


# ---------------------------------------------------------------------------
# Hive Metastore to Iceberg readiness
# ---------------------------------------------------------------------------


class _Lenient(BaseModel):
    # Hive Metastore exports carry many unrelated fields (owner, createTime, ...).
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class HiveColumn(_Lenient):
    name: str = Field(min_length=1)
    type: str = Field(min_length=1)


class HiveSerde(_Lenient):
    serialization_lib: str | None = Field(None, alias="serializationLib")


class HiveStorage(_Lenient):
    cols: list[HiveColumn] = Field(default_factory=list)
    input_format: str | None = Field(None, alias="inputFormat")
    serde_info: HiveSerde = Field(default_factory=HiveSerde, alias="serdeInfo")
    num_buckets: int | None = Field(None, alias="numBuckets")
    bucket_cols: list[str] = Field(default_factory=list, alias="bucketCols")


class HiveTable(_Lenient):
    """A Hive Metastore ``Table`` as exported to JSON (Thrift field names)."""

    db_name: str = Field(alias="dbName", min_length=1)
    table_name: str = Field(alias="tableName", min_length=1)
    table_type: str = Field("MANAGED_TABLE", alias="tableType")
    parameters: dict[str, str] = Field(default_factory=dict)
    partition_keys: list[HiveColumn] = Field(default_factory=list, alias="partitionKeys")
    sd: HiveStorage = Field(default_factory=HiveStorage)


def _split_top_level(text: str) -> list[str]:
    parts, depth, start = [], 0, 0
    for index, char in enumerate(text):
        if char in "<(":
            depth += 1
        elif char in ">)":
            depth -= 1
        elif char == "," and depth == 0:
            parts.append(text[start:index].strip())
            start = index + 1
    parts.append(text[start:].strip())
    return [p for p in parts if p]


def hive_to_iceberg_type(hive_type: str) -> tuple[str | None, str, str | None]:
    """Map a Hive column type to Iceberg.

    Returns ``(iceberg_type, conversion, note)`` where conversion is ``same``,
    ``promoted`` (the type changes on the way) or ``unsupported``.
    """
    value = " ".join(hive_type.strip().lower().split())
    simple = {
        "int": "int",
        "integer": "int",
        "bigint": "long",
        "float": "float",
        "double": "double",
        "double precision": "double",
        "string": "string",
        "boolean": "boolean",
        "binary": "binary",
        "date": "date",
        "timestamp": "timestamp",
        "timestamp with local time zone": "timestamptz",
    }
    if value in simple:
        return simple[value], "same", None
    if value in ("tinyint", "smallint"):
        return "int", "promoted", f"Iceberg has no {value}; values are read as int."
    if value.startswith("varchar"):
        return "string", "promoted", "The varchar length limit is not kept by Iceberg string."
    if value.startswith("char"):
        return (
            "string",
            "promoted",
            (
                "Hive char pads values with trailing spaces; equality and length checks may change "
                "as Iceberg string."
            ),
        )
    if value == "decimal":
        return "decimal(10,0)", "same", "Hive decimal without parameters means decimal(10,0)."
    if _decimal(value):
        return value.replace(" ", ""), "same", None
    for prefix, kind in (("array<", "list"), ("map<", "map"), ("struct<", "struct")):
        if value.startswith(prefix) and value.endswith(">"):
            inner = value[len(prefix) : -1]
            if kind == "struct":
                members = [m.split(":", 1)[1] for m in _split_top_level(inner) if ":" in m]
            else:
                members = _split_top_level(inner)
            if not members:
                return None, "unsupported", f"Could not parse nested Hive type {hive_type!r}."
            mapped = [hive_to_iceberg_type(m) for m in members]
            if any(m[0] is None for m in mapped):
                return None, "unsupported", f"A nested element of {kind} has no Iceberg type."
            notes = [m[2] for m in mapped if m[2]]
            conversion = "promoted" if any(m[1] == "promoted" for m in mapped) else "same"
            return kind, conversion, "; ".join(notes) or None
    if value.startswith("uniontype"):
        return None, "unsupported", "Iceberg has no union type."
    if value.startswith("interval") or value == "void":
        return None, "unsupported", f"Hive {value} cannot be stored in an Iceberg table."
    return None, "unsupported", f"Unrecognized Hive type {hive_type!r}."


_REWRITE_FORMATS = {"text", "csv", "json", "sequencefile", "rcfile"}


def hive_storage_format(table: HiveTable) -> str:
    text = f"{table.sd.input_format or ''} {table.sd.serde_info.serialization_lib or ''}".lower()
    for needle, name in (("parquet", "parquet"), ("orc", "orc"), ("avro", "avro")):
        if needle in text:
            return name
    if "opencsvserde" in text:
        return "csv"
    if "jsonserde" in text:
        return "json"
    if "sequencefileinputformat" in text:
        return "sequencefile"
    if "rcfileinputformat" in text:
        return "rcfile"
    if "textinputformat" in text:
        return "text"
    return "unknown"


TableStatus = Literal[
    "ready",
    "ready_with_type_changes",
    "rewrite_required",
    "blocked",
    "unknown",
    "already_iceberg",
    "not_applicable",
]


def _type_for_dialect(iceberg_type: str, dialect: str) -> str | None:
    generic = {"int": "INT", "long": "BIGINT", "string": "VARCHAR"}.get(iceberg_type)
    return exp.DataType.build(generic).sql(dialect=dialect) if generic else None


def assess_hive_table(
    table: HiveTable, *, project_id: str | None = None, dialect: str = "duckdb"
) -> dict:
    """Assess whether one Hive table can move to Iceberg, and what changes on the way."""
    name = f"{table.db_name}.{table.table_name}"
    params = {k.lower(): str(v).lower() for k, v in table.parameters.items()}
    issues: list[dict] = []

    def issue(code: str, severity: str, message: str) -> None:
        issues.append({"code": code, "severity": severity, "message": message})

    base = {"table": name, "table_type": table.table_type}
    if params.get("table_type") == "iceberg" or "icebergstoragehandler" in params.get(
        "storage_handler", ""
    ):
        return {**base, "status": "already_iceberg", "migration_path": "none",
                "storage_format": "iceberg", "columns": [], "issues": [],
                "implied_type_changes": [], "downstream_requests": []}  # fmt: skip
    if table.table_type.upper() in ("VIRTUAL_VIEW", "MATERIALIZED_VIEW"):
        issue(
            "VIEW",
            "info",
            "Views are not moved by in-place migration; translate the view SQL separately.",
        )
        return {**base, "status": "not_applicable", "migration_path": "none",
                "storage_format": None, "columns": [], "issues": issues,
                "implied_type_changes": [], "downstream_requests": []}  # fmt: skip

    storage = hive_storage_format(table)
    columns, unsupported, promoted = [], False, []
    partition_names = {c.name for c in table.partition_keys}
    for column in [*table.sd.cols, *table.partition_keys]:
        iceberg_type, conversion, note = hive_to_iceberg_type(column.type)
        columns.append(
            {
                "name": column.name,
                "hive_type": column.type,
                "iceberg_type": iceberg_type,
                "conversion": conversion,
                "partition_key": column.name in partition_names,
                "note": note,
            }
        )
        if conversion == "unsupported":
            unsupported = True
            issue("UNSUPPORTED_TYPE", "blocker", f"{column.name}: {note}")
        elif conversion == "promoted":
            promoted.append(columns[-1])

    acid = params.get("transactional") == "true"
    if acid:
        issue(
            "HIVE_ACID",
            "rewrite",
            "Hive ACID tables keep base and delta directories that in-place migration cannot "
            "register; copy the current snapshot into a new Iceberg table.",
        )
    if storage in _REWRITE_FORMATS:
        issue(
            "FILE_FORMAT",
            "rewrite",
            f"In-place migration registers only Parquet, ORC and Avro files; {storage} data "
            "must be rewritten.",
        )
    elif storage == "unknown":
        issue("FILE_FORMAT_UNKNOWN", "review", "The storage format could not be identified.")
    if table.sd.bucket_cols or (table.sd.num_buckets or 0) > 0:
        issue(
            "HIVE_BUCKETING",
            "review",
            "Hive bucketing uses a different hash than Iceberg's bucket transform and is not "
            "mapped by this check; queries that rely on bucketed joins need review.",
        )
    if table.partition_keys:
        issue(
            "PARTITION_KEYS",
            "info",
            "Hive partition columns become identity partition fields; queries keep working, "
            "but consider Iceberg transforms (for example days(ts)) for new data.",
        )

    if unsupported:
        status, path = "blocked", "none"
    elif acid or storage in _REWRITE_FORMATS:
        status, path = "rewrite_required", "rewrite"
    elif storage == "unknown":
        status, path = "unknown", "unknown"
    else:
        status = "ready_with_type_changes" if promoted else "ready"
        path = "in_place"

    implied = [
        {
            "column": c["name"],
            "hive_type": c["hive_type"],
            "iceberg_type": c["iceberg_type"],
            "reason": c["note"],
        }
        for c in promoted
    ]
    downstream = []
    if project_id and status != "blocked":
        for change in implied:
            new_type = _type_for_dialect(change["iceberg_type"], dialect)
            if new_type is None:
                continue  # nested promotions are reported but not expressed as column requests
            request = ChangeRequest(
                request_id=f"iceberg-{table.db_name}-{table.table_name}-{change['column']}",
                project_id=project_id,
                schema_name=table.db_name,
                table=table.table_name,
                column=change["column"],
                kind="type",
                new_type=new_type,
            )
            downstream.append(request.model_dump(exclude_none=True))
    return {
        **base,
        "status": status,
        "migration_path": path,
        "storage_format": storage,
        "columns": columns,
        "issues": issues,
        "implied_type_changes": implied,
        "downstream_requests": downstream,
    }


def assess_hive_export(raw: dict, *, project_id: str | None = None, dialect: str = "duckdb"):
    """Assess every table in a Hive Metastore export: ``{"tables": [...]}``."""
    tables = [HiveTable.model_validate(item) for item in raw.get("tables", [])]
    if not tables:
        raise ValueError("The Hive Metastore export contains no tables")
    names = [f"{t.db_name}.{t.table_name}" for t in tables]
    if len(names) != len(set(names)):
        raise ValueError("The Hive Metastore export lists a table more than once")
    results = [assess_hive_table(t, project_id=project_id, dialect=dialect) for t in tables]
    counts: dict[str, int] = {}
    for item in results:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    return {
        "report": "hive_to_iceberg_readiness",
        "report_version": 1,
        "table_count": len(results),
        "status_counts": dict(sorted(counts.items())),
        "tables": results,
        "limitations": [
            (
                "Reads metadata only; data files are not opened, so file-level schema drift, "
                "mixed formats within a table and corrupt files are not detected."
            ),
            (
                "Rules cover Iceberg format versions 1 and 2 and the Parquet, ORC and Avro formats "
                "that in-place migration can register."
            ),
            (
                "Downstream requests describe the type changes consumers see after migration; run "
                "them through the dbt lineage review before cutover."
            ),
            "No migration is executed or authorized by this report.",
        ],
    }
