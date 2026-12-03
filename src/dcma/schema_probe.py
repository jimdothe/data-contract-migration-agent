"""DuckDB schema-only counterfactual binding in private, empty in-memory catalogs.

Only DESCRIBE is applied to registered compiled SELECTs. No customer connection,
row copy, query-result execution or customer DDL is available to this module.
Binding success is not a value, constraint, behavior or migration-safety proof.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Literal

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import build_scope

from dcma.contracts import ChangeRequest
from dcma.workspace import Workspace

Status = Literal[
    "baseline_invalid",
    "unsupported",
    "binding_failure",
    "schema_changed",
    "schema_unchanged",
    "blocked",
]
_FUNCTIONS = frozenset(
    [
        "ABS",
        "AND",
        "AVG",
        "CASE",
        "CAST",
        "CEIL",
        "COALESCE",
        "CONCAT",
        "CONCAT_WS",
        "COUNT",
        "DATE_ADD",
        "DATE_DIFF",
        "DATE_TRUNC",
        "DENSE_RANK",
        "EXTRACT",
        "FLOOR",
        "GREATEST",
        "IF",
        "LAG",
        "LEAD",
        "LEAST",
        "LENGTH",
        "LOWER",
        "MAX",
        "MIN",
        "MOD",
        "NULLIF",
        "OR",
        "RANK",
        "REGEXP_LIKE",
        "REPLACE",
        "ROUND",
        "ROW_NUMBER",
        "SIGN",
        "SPLIT_PART",
        "SQRT",
        "STR_TO_TIME",
        "SUBSTRING",
        "SUM",
        "TIMESTAMP_TRUNC",
        "TIME_TO_STR",
        "TRIM",
        "TRY_CAST",
        "UPPER",
    ]
)
_SCALARS = frozenset(
    [
        "BOOLEAN",
        "TINYINT",
        "SMALLINT",
        "INTEGER",
        "INT",
        "BIGINT",
        "HUGEINT",
        "INT128",
        "UTINYINT",
        "USMALLINT",
        "UINTEGER",
        "UBIGINT",
        "UHUGEINT",
        "UINT128",
        "FLOAT",
        "REAL",
        "DOUBLE",
        "VARCHAR",
        "TEXT",
        "BLOB",
        "DATE",
        "TIME",
        "TIMETZ",
        "TIMESTAMP",
        "TIMESTAMP_S",
        "TIMESTAMP_MS",
        "TIMESTAMP_NS",
        "TIMESTAMPTZ",
        "INTERVAL",
        "UUID",
        "BIT",
    ]
)


class UnsupportedProbe(ValueError):
    pass


@dataclass(frozen=True)
class ColumnSchema:
    name: str
    type: str


@dataclass
class ModelProbe:
    status: Status
    reason: str
    before_schema: list[ColumnSchema] = field(default_factory=list)
    after_schema: list[ColumnSchema] = field(default_factory=list)
    build_failed: bool = False
    output_changes: list[dict] = field(default_factory=list)


@dataclass
class ProbeResult:
    supported: bool
    reason: str
    models: dict[str, ModelProbe]
    manifest_sha256: str
    catalog_sha256: str
    database_sha256: str
    request_sha256: str
    engine_version: str = duckdb.__version__
    method: str = "duckdb_empty_catalog_describe"
    metadata_only: bool = True
    limitations: tuple[str, ...] = (
        "No customer rows were copied and no proposed migration or customer SELECT was executed.",
        "Binding and output-schema checks do not establish value equality, cast feasibility, NULL behavior or future safety.",
        "Only allowlisted DuckDB SELECT syntax, scalar functions and registered catalog relations are supported.",
        "Parser/deadline checks are bounded between operations, not a hostile-process CPU sandbox.",
    )

    def to_dict(self) -> dict:
        return asdict(self)


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value or len(value) > 256:
        raise UnsupportedProbe("Unsupported relation or column identifier")
    return '"' + value.replace('"', '""') + '"'


def _type(value: str) -> str:
    if not isinstance(value, str):
        raise UnsupportedProbe("Missing scalar catalog type")
    normalized = " ".join(value.upper().split())
    if normalized in _SCALARS or normalized in {"TIMESTAMP WITH TIME ZONE", "TIME WITH TIME ZONE"}:
        return exp.DataType.build(normalized, dialect="duckdb").sql(dialect="duckdb")
    match = re.fullmatch(r"DECIMAL\s*\(\s*([0-9]{1,2})\s*,\s*([0-9]{1,2})\s*\)", normalized)
    if match and 1 <= int(match[1]) <= 38 and 0 <= int(match[2]) <= int(match[1]):
        return f"DECIMAL({int(match[1])}, {int(match[2])})"
    raise UnsupportedProbe("Catalog type is outside the validated scalar type allowlist")


def _key(database, schema, name):
    return ((database or "").lower(), schema.lower(), name.lower())


def safe_literal_series_table(table: exp.Table) -> bool:
    """Recognize one bounded, source-independent integer table generator.

    This is deliberately not a name-based function allowlist. It does not accept
    anonymous/UDF functions, RANGE, timestamps, expressions, parameters, columns,
    ordinality or correlated inputs. DESCRIBE may bind it; no rows are executed.
    """
    if type(table) is not exp.Table or type(table.this) is not exp.GenerateSeries:
        return False
    if set(table.args) - {"this", "db", "catalog", "alias"} or table.db or table.catalog:
        return False
    series = table.this
    if set(series.args) - {"start", "end", "step", "is_end_exclusive"}:
        return False
    if series.args.get("is_end_exclusive") is not False:
        return False

    def integer(node):
        sign = 1
        if type(node) is exp.Neg:
            sign, node = -1, node.this
        if type(node) is not exp.Literal or node.is_string:
            return None
        value = str(node.this)
        if len(value) > 10 or not re.fullmatch(r"[0-9]+", value):
            return None
        value = sign * int(value)
        return value if abs(value) <= 1_000_000_000 else None

    start, end = integer(series.args.get("start")), integer(series.args.get("end"))
    step = integer(series.args["step"]) if series.args.get("step") is not None else 1
    if start is None or end is None or step is None or step == 0:
        return False
    count = (abs(end - start) // abs(step) + 1) if (end - start) * step >= 0 else 0
    if count > 100000:
        return False
    alias = table.args.get("alias")
    if alias is not None:
        if type(alias) is not exp.TableAlias or set(alias.args) - {"this", "columns"}:
            return False
        identifiers = [alias.this, *(alias.args.get("columns") or [])]
        if len(identifiers) > 2 or any(
            type(identifier) is not exp.Identifier
            or not identifier.name
            or len(identifier.name) > 256
            or "\x00" in identifier.name
            for identifier in identifiers
        ):
            return False
    return True


def _literal_integer(node):
    sign = 1
    if type(node) is exp.Neg:
        sign, node = -1, node.this
    if type(node) is not exp.Literal or node.is_string:
        return None
    text = str(node.this)
    if len(text) > 10 or not re.fullmatch(r"[0-9]+", text):
        return None
    value = sign * int(text)
    return value if abs(value) <= 1_000_000_000 else None


def safe_static_unpivot(pivot: exp.Pivot, input_columns: set[str]) -> bool:
    """Validate one static single-value/name UNPIVOT against its input schema.

    This validates names and syntax, not row membership or NULL-value behavior.
    A qualified input column must refer to the underlying relation's own alias.
    """
    if type(pivot) is not exp.Pivot or pivot.args.get("unpivot") is not True:
        return False
    if set(pivot.args) - {
        "expressions",
        "fields",
        "unpivot",
        "include_nulls",
        "default_on_null",
        "group",
        "alias",
    }:
        return False
    if (
        pivot.args.get("include_nulls") is not None
        and type(pivot.args["include_nulls"]) is not bool
    ):
        return False
    if (
        pivot.args.get("default_on_null") not in (None, False)
        or pivot.args.get("group") is not None
    ):
        return False
    if (
        not isinstance(input_columns, set)
        or not input_columns
        or any(not isinstance(name, str) or not name or len(name) > 256 for name in input_columns)
    ):
        return False
    columns = {name.lower() for name in input_columns}
    if len(columns) != len(input_columns):
        return False
    parent_alias = (
        pivot.parent.alias_or_name if isinstance(pivot.parent, (exp.Table, exp.Subquery)) else ""
    )

    def identifier_column(node, *, input_column=False):
        return (
            type(node) is exp.Column
            and type(node.this) is exp.Identifier
            and bool(node.name)
            and len(node.name) <= 256
            and "\x00" not in node.name
            and not node.db
            and not node.catalog
            and (
                not node.table
                or (
                    input_column
                    and bool(parent_alias)
                    and node.table.lower() == parent_alias.lower()
                )
            )
        )

    values, fields = pivot.args.get("expressions") or [], pivot.args.get("fields") or []
    if (
        len(values) != 1
        or not identifier_column(values[0])
        or len(fields) != 1
        or type(fields[0]) is not exp.In
    ):
        return False
    field = fields[0]
    if set(field.args) - {"this", "expressions"} or not identifier_column(field.this):
        return False
    if values[0].name.lower() == field.this.name.lower():
        return False
    inputs = field.args.get("expressions") or []
    if not 1 <= len(inputs) <= 1024:
        return False
    selected, labels = set(), set()
    for item in inputs:
        label = None
        if type(item) is exp.PivotAlias:
            if (
                set(item.args) != {"this", "alias"}
                or type(item.args.get("alias")) is not exp.Literal
                or not item.args["alias"].is_string
            ):
                return False
            label = str(item.args["alias"].this)
            if not label or len(label) > 256 or "\x00" in label:
                return False
            item = item.this
        if (
            not identifier_column(item, input_column=True)
            or item.name.lower() not in columns
            or item.name.lower() in selected
        ):
            return False
        label = item.name if label is None else label
        if label in labels:
            return False
        labels.add(label)
        selected.add(item.name.lower())
    if {values[0].name.lower(), field.this.name.lower()} & (columns - selected):
        return False
    alias = pivot.args.get("alias")
    return not (
        alias is not None
        and (
            type(alias) is not exp.TableAlias
            or type(alias.this) is not exp.Identifier
            or not alias.name
            or len(alias.name) > 256
            or bool(alias.args.get("columns"))
        )
    )


def normalize_static_unpivot_root(tree):
    """Normalize only explicit simplified DuckDB UNPIVOT into SELECT syntax."""
    if type(tree) is not exp.Pivot:
        return tree
    if (
        tree.args.get("unpivot") is not True
        or set(tree.args) - {"this", "expressions", "using", "group", "unpivot", "into", "with_"}
        or tree.args.get("using") not in (None, False)
        or tree.args.get("group") is not None
    ):
        raise UnsupportedProbe("Only static explicit single-output UNPIVOT is supported")
    into = tree.args.get("into")
    if (
        type(tree.this) is not exp.Table
        or type(into) is not exp.UnpivotColumns
        or len(into.expressions) != 1
    ):
        raise UnsupportedProbe(
            "UNPIVOT requires one explicit name/value output and registered table"
        )
    table = tree.this.copy()
    if table.args.get("pivots"):
        raise UnsupportedProbe("Stacked UNPIVOT is unsupported")
    pivot = exp.Pivot(
        expressions=[into.expressions[0].copy()],
        fields=[
            exp.In(this=into.this.copy(), expressions=[item.copy() for item in tree.expressions])
        ],
        unpivot=True,
    )
    table.set("pivots", [pivot])
    normalized = exp.select("*").from_(table)
    if tree.args.get("with_") is not None:
        normalized.set("with_", tree.args["with_"].copy())
    return normalized


def _literal_date(node):
    if type(node) is exp.DateTrunc:
        unit = node.args.get("unit")
        value = _literal_date(node.this)
        if type(unit) is not exp.Literal or value is None:
            return None
        if str(unit.this).upper() == "MONTH":
            return value.replace(day=1)
        if str(unit.this).upper() == "YEAR":
            return value.replace(month=1, day=1)
        return value if str(unit.this).upper() == "DAY" else None
    if type(node) is not exp.Cast or node.args.get("to").sql(dialect="duckdb") != "DATE":
        return None
    if type(node.this) is not exp.Literal or not node.this.is_string:
        return None
    try:
        return date.fromisoformat(str(node.this.this))
    except ValueError:
        return None


def _safe_recursive_clause(clause: exp.With) -> bool:
    """Narrow literal recursive generators, not general recursive-query support.

    The anchor/step/termination types are established structurally. In particular
    an arbitrary recursive cast is not trusted merely because DESCRIBE reports
    the anchor's output type without executing recursive rows.
    """
    if len(clause.expressions) != 1:
        return False
    cte = clause.expressions[0]
    if (
        type(cte) is not exp.CTE
        or type(cte.this) is not exp.Union
        or cte.this.args.get("distinct") is not False
    ):
        return False
    anchor, recursive = cte.this.this, cte.this.expression
    if type(anchor) is not exp.Select or type(recursive) is not exp.Select:
        return False
    if any(value for key, value in anchor.args.items() if key != "expressions") or any(
        value
        for key, value in recursive.args.items()
        if key not in {"expressions", "from_", "where"}
    ):
        return False
    if len(anchor.selects) != 1 or len(recursive.selects) != 1:
        return False
    alias_columns = cte.args.get("alias").args.get("columns") or []
    if len(alias_columns) > 1:
        return False
    column_name = alias_columns[0].name if alias_columns else anchor.selects[0].alias_or_name
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,255}", column_name or ""):
        return False
    from_clause, where = recursive.args.get("from_"), recursive.args.get("where")
    if (
        type(from_clause) is not exp.From
        or type(from_clause.this) is not exp.Table
        or where is None
    ):
        return False
    table = from_clause.this
    if (
        table.name.lower() != cte.alias_or_name.lower()
        or table.db
        or table.catalog
        or not isinstance(table.this, exp.Identifier)
    ):
        return False
    if set(table.args) - {"this", "db", "catalog", "alias"}:
        return False
    if table.args.get("alias") and table.args["alias"].args.get("columns"):
        return False

    def self_column(node):
        return (
            type(node) is exp.Column
            and node.name.lower() == column_name.lower()
            and not node.db
            and not node.catalog
            and (not node.table or node.table.lower() == table.alias_or_name.lower())
        )

    step_expression = recursive.selects[0].unalias()
    if type(step_expression) is not exp.Add or not self_column(step_expression.this):
        return False
    initial = anchor.selects[0].unalias()
    start, step, bound = (
        _literal_integer(initial),
        _literal_integer(step_expression.expression),
        None,
    )
    condition = where.this
    if type(condition) not in {exp.LT, exp.LTE, exp.GT, exp.GTE} or not self_column(condition.this):
        return False
    if start is not None and step is not None:
        bound = _literal_integer(condition.expression)
    else:
        start, bound = _literal_date(initial), _literal_date(condition.expression)
        interval = step_expression.expression
        if start is None or bound is None or type(interval) is not exp.Interval:
            return False
        literal, unit = interval.this, interval.args.get("unit")
        if (
            type(literal) is not exp.Literal
            or not re.fullmatch(r"-?[0-9]{1,4}", str(literal.this))
            or type(unit) is not exp.Var
            or str(unit.this).upper() not in {"YEAR", "MONTH", "WEEK", "DAY"}
        ):
            return False
        step = int(literal.this)
    if start is None or bound is None or not step:
        return False
    if (step > 0 and type(condition) not in {exp.LT, exp.LTE}) or (
        step < 0 and type(condition) not in {exp.GT, exp.GTE}
    ):
        return False
    distance = (bound - start).days if isinstance(start, date) else bound - start
    return distance * step >= 0 and abs(distance) // abs(step) + 2 <= 100000


def _relations(workspace: Workspace):
    result = {}
    uids = {}
    for group, nodes in (("sources", workspace.sources), ("nodes", workspace.nodes)):
        for uid, node in nodes.items():
            item = workspace.catalog.get(group, {}).get(uid)
            if not item or not item.get("columns"):
                raise UnsupportedProbe("Registered source/model catalog schema is incomplete")
            metadata = item.get("metadata", {})
            database = metadata.get("database") or node.get("database") or ""
            schema = metadata.get("schema") or node.get("schema")
            name = metadata.get("name") or node.get("identifier", node.get("alias", node["name"]))
            if database.lower() in {"system", "temp"} or schema.lower() in {
                "information_schema",
                "pg_catalog",
            }:
                raise UnsupportedProbe("System catalogs are not supported")
            for identifier in (database or "memory", schema, name):
                _identifier(identifier)
            columns = sorted(
                item["columns"].values(),
                key=lambda column: (column.get("index", 0), column["name"]),
            )
            if not 1 <= len(columns) <= 1024:
                raise UnsupportedProbe("Catalog column limit exceeded")
            shape = [ColumnSchema(column["name"], _type(column["type"])) for column in columns]
            for column in shape:
                _identifier(column.name)
            key = _key(database, schema, name)
            if key in result or len({column.name.lower() for column in shape}) != len(shape):
                raise UnsupportedProbe("Catalog relations or column names are ambiguous")
            result[key] = (database, schema, name, shape)
            uids[uid] = key
    if not 1 <= len(result) <= 256:
        raise UnsupportedProbe("Catalog relation limit exceeded")
    return result, uids


def _select(sql: str, relations: dict) -> tuple[str, set]:
    if not isinstance(sql, str) or not sql.strip() or len(sql.encode()) > 256 * 1024:
        raise UnsupportedProbe("Compiled SELECT is missing or exceeds its limit")
    try:
        parsed = sqlglot.parse(sql, read="duckdb")
    except (sqlglot.errors.SqlglotError, RecursionError, ValueError):
        raise UnsupportedProbe("Compiled SQL cannot be parsed within supported syntax") from None
    if len(parsed) != 1:
        raise UnsupportedProbe("Only one SELECT or SELECT set operation is supported")
    tree = normalize_static_unpivot_root(parsed[0])
    if not isinstance(tree, (exp.Select, exp.SetOperation)):
        raise UnsupportedProbe("Only one SELECT or SELECT set operation is supported")
    nodes = list(tree.walk())
    if len(nodes) > 20000:
        raise UnsupportedProbe("Compiled SELECT complexity limit exceeded")
    prohibited = tuple(
        getattr(exp, name)
        for name in (
            "DDL",
            "DML",
            "Command",
            "Into",
            "Copy",
            "Attach",
            "Detach",
            "Pragma",
            "Parameter",
            "Placeholder",
            "TableSample",
            "Lambda",
        )
        if hasattr(exp, name)
    )
    if any(isinstance(node, prohibited) for node in nodes) or any(
        node.args.get("recursive") and not _safe_recursive_clause(node)
        for node in tree.find_all(exp.With)
    ):
        raise UnsupportedProbe("Commands, parameters, sampling or recursive SQL are unsupported")
    if any(
        str(join.args.get("method", "")).upper() == "NATURAL" for join in tree.find_all(exp.Join)
    ):
        raise UnsupportedProbe(
            "Implicit NATURAL JOIN key changes require separate semantic analysis"
        )
    if any(
        not (
            type(node) is exp.GenerateSeries
            and type(node.parent) is exp.Table
            and safe_literal_series_table(node.parent)
        )
        and (isinstance(node, exp.Anonymous) or node.sql_name() not in _FUNCTIONS)
        for node in tree.find_all(exp.Func)
    ):
        raise UnsupportedProbe("Function is outside the validated scalar built-in allowlist")
    scope = build_scope(tree)
    if scope is None:
        raise UnsupportedProbe("Unsupported SELECT scope")
    referenced, validated_unpivots = set(), set()
    for sub_scope in scope.traverse():
        for _name, source in sub_scope.selected_sources.values():
            if not isinstance(source, exp.Table):
                continue
            if safe_literal_series_table(source):
                continue
            if not isinstance(source.this, exp.Identifier):
                raise UnsupportedProbe("Table functions and file relations are unsupported")
            candidates = [
                key
                for key in relations
                if key[2] == source.name.lower()
                and (not source.db or key[1] == source.db.lower())
                and (not source.catalog or key[0] == source.catalog.lower())
            ]
            if len(candidates) != 1:
                raise UnsupportedProbe(
                    "Physical relation is not uniquely registered in the catalog"
                )
            key = candidates[0]
            database, schema, name, _shape = relations[key]
            pivots = source.args.get("pivots") or []
            if len(pivots) > 1 or any(
                not safe_static_unpivot(pivot, {column.name for column in _shape})
                for pivot in pivots
            ):
                raise UnsupportedProbe(
                    "UNPIVOT is not a validated static registered-column transform"
                )
            validated_unpivots.update(id(pivot) for pivot in pivots)
            source.set("catalog", exp.to_identifier(database or "memory", quoted=True))
            source.set("db", exp.to_identifier(schema, quoted=True))
            source.set("this", exp.to_identifier(name, quoted=True))
            referenced.add(key)
    for pivot in tree.find_all(exp.Pivot):
        if id(pivot) in validated_unpivots:
            continue
        # CTE/subquery input fields are verified by baseline DESCRIBE. Here the
        # static selector shape is checked independently; the enclosing scope's
        # physical relation closure was already restricted to registered tables.
        fields = pivot.args.get("fields") or []
        inputs = (
            fields[0].args.get("expressions") or []
            if len(fields) == 1 and type(fields[0]) is exp.In
            else []
        )
        names = {
            item.this.name
            if type(item) is exp.PivotAlias and type(item.this) is exp.Column
            else item.name
            for item in inputs
            if type(item) is exp.Column
            or (type(item) is exp.PivotAlias and type(item.this) is exp.Column)
        }
        if not isinstance(pivot.parent, (exp.Table, exp.Subquery)) or not safe_static_unpivot(
            pivot, names
        ):
            raise UnsupportedProbe("PIVOT or nonstatic UNPIVOT is unsupported")
    # Every Table must be a physical registered source or a CTE identifier.
    if any(
        not isinstance(table.this, exp.Identifier) and not safe_literal_series_table(table)
        for table in tree.find_all(exp.Table)
    ):
        raise UnsupportedProbe("Dynamic/table-function relations are unsupported")
    return tree.sql(dialect="duckdb"), referenced


def _name(relation):
    database, schema, name, _columns = relation
    return ".".join(_identifier(value) for value in (database or "memory", schema, name))


def _table(con, relation, columns):
    con.execute(f"DROP TABLE IF EXISTS {_name(relation)}")
    declarations = ", ".join(
        f"{_identifier(column.name)} {_type(column.type)}" for column in columns
    )
    con.execute(f"CREATE TABLE {_name(relation)} ({declarations})")


def _connect(relations, *, deadline=None):
    con = duckdb.connect(
        ":memory:",
        config={
            "enable_external_access": False,
            "autoload_known_extensions": False,
            "autoinstall_known_extensions": False,
            "threads": 1,
            "memory_limit": "128MB",
            "max_temp_directory_size": "0B",
        },
    )
    timer = None
    try:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            timer = threading.Timer(remaining, con.interrupt)
            timer.start()
        databases = {relation[0] for relation in relations.values() if relation[0]}
        for database in sorted(databases):
            if database.lower() != "memory":
                con.execute(f"ATTACH ':memory:' AS {_identifier(database)}")
        for database, schema in sorted(
            {(relation[0] or "memory", relation[1]) for relation in relations.values()}
        ):
            con.execute(
                f"CREATE SCHEMA IF NOT EXISTS {_identifier(database)}.{_identifier(schema)}"
            )
        for relation in relations.values():
            _table(con, relation, relation[3])
        return con
    except Exception:
        con.close()
        raise
    finally:
        if timer is not None:
            timer.cancel()


def _describe(con, sql):
    # This is intentionally DESCRIBE, never execute(sql), CTAS or customer DDL.
    rows = con.execute("DESCRIBE " + sql).fetchall()
    if not 1 <= len(rows) <= 1024:
        raise UnsupportedProbe("Described output exceeds its column limit")
    columns = [ColumnSchema(row[0], _type(row[1])) for row in rows]
    if len({column.name.lower() for column in columns}) != len(columns):
        raise UnsupportedProbe("Duplicate output names are unsupported")
    for column in columns:
        _identifier(column.name)
    return columns


def probe_workspace(
    workspace: Workspace, request: ChangeRequest, *, timeout_seconds: float = 5.0
) -> ProbeResult:
    """Bind baseline/proposed registered SQL using empty private schemas only.

    Callers must validate workspace freshness before and after using the result.
    A new probe is performed for each invocation; no persisted result is reused.
    """
    result = ProbeResult(
        supported=False,
        reason="Schema probe did not complete",
        models={},
        manifest_sha256=workspace.manifest_hash,
        catalog_sha256=workspace.catalog_hash,
        database_sha256=workspace.database_hash,
        request_sha256=hashlib.sha256(
            json.dumps(request.model_dump(), sort_keys=True).encode()
        ).hexdigest(),
    )
    if (
        type(timeout_seconds) not in (int, float)
        or not math.isfinite(timeout_seconds)
        or not 0 < timeout_seconds <= 30
    ):
        raise ValueError("Schema probe timeout must be finite and in (0,30] seconds")
    if workspace.project.dialect != "duckdb" or workspace.project.database.kind != "duckdb":
        result.reason = "Only the validated DuckDB engine is supported"
        return result
    if not 1 <= len(workspace.models) <= 64 or request.project_id != workspace.project.project_id:
        result.reason = "Registered model scope or project identity is unsupported"
        return result
    started = time.monotonic()
    deadline = started + timeout_seconds
    if getattr(workspace, "deadline", None) is not None:
        deadline = min(deadline, workspace.deadline)
    connections, timers = [], []
    try:
        if workspace.database_hash is None or time.monotonic() >= deadline:
            raise TimeoutError
        relations, uids = _relations(workspace)
        source_uid, _ = workspace.source(request)
        source_key = uids[source_uid]
        proposed = dict(relations)
        columns = list(proposed[source_key][3])
        matches = [index for index, column in enumerate(columns) if column.name == request.column]
        if len(matches) != 1:
            raise UnsupportedProbe("Requested column is absent from the source catalog")
        index = matches[0]
        if request.kind == "rename":
            _identifier(request.new_name)
            if any(
                column.name.lower() == request.new_name.lower()
                for i, column in enumerate(columns)
                if i != index
            ):
                raise UnsupportedProbe("Proposed source rename collides with an existing column")
            columns[index] = ColumnSchema(request.new_name, columns[index].type)
        elif request.kind == "type":
            columns[index] = ColumnSchema(columns[index].name, _type(request.new_type))
        proposed[source_key] = (*relations[source_key][:3], columns)
        queries, parents, rejected = {}, {}, {}
        keys_to_models = {uids[uid]: name for name, uid in workspace.models.items()}
        total_sql_bytes = 0
        for model, uid in workspace.models.items():
            if time.monotonic() >= deadline:
                raise TimeoutError
            try:
                sql = workspace.read_model(model)["compiled_sql"]
                total_sql_bytes += len(sql.encode())
                if total_sql_bytes > 2 * 1024 * 1024:
                    raise UnsupportedProbe("Total compiled SQL limit exceeded")
                queries[model], referenced = _select(sql, relations)
                physical_parents = {
                    keys_to_models[key] for key in referenced if key in keys_to_models
                }
                declared = {
                    name
                    for name, parent_uid in workspace.models.items()
                    if parent_uid in workspace.nodes[uid].get("depends_on", {}).get("nodes", [])
                }
                if physical_parents - declared:
                    raise UnsupportedProbe(
                        "Physical model references disagree with declared dbt dependencies"
                    )
                parents[model] = physical_parents | declared
            except (UnsupportedProbe, sqlglot.errors.SqlglotError, ValueError, RecursionError):
                rejected[model] = ModelProbe(
                    "unsupported",
                    "SQL or registered relation is outside the validated schema-probe scope",
                )
                parents[model] = set()
        pending, ordered = set(workspace.models), []
        while pending:
            ready = sorted(model for model in pending if not parents[model].intersection(pending))
            if not ready:
                raise UnsupportedProbe("Cyclic model dependencies are unsupported")
            ordered.extend(ready)
            pending.difference_update(ready)
        for mapping in (relations, proposed):
            if time.monotonic() >= deadline:
                raise UnsupportedProbe("Schema probe deadline exceeded")
            con = _connect(mapping, deadline=deadline)
            connections.append(con)
            timer = threading.Timer(max(0.001, deadline - time.monotonic()), con.interrupt)
            timer.start()
            timers.append(timer)
        before, after = connections
        for model in ordered:
            if time.monotonic() >= deadline:
                raise UnsupportedProbe("Schema probe deadline exceeded")
            if model in rejected:
                result.models[model] = rejected[model]
                continue
            parent_results = [result.models[parent] for parent in parents[model]]
            if any(parent.build_failed for parent in parent_results):
                result.models[model] = ModelProbe(
                    "blocked", "A required proposed parent cannot bind", build_failed=True
                )
                continue
            if any(
                parent.status in {"unsupported", "baseline_invalid"} for parent in parent_results
            ):
                result.models[model] = ModelProbe(
                    "unsupported", "A required parent has no validated baseline/proposed schema"
                )
                continue
            relation = relations[uids[workspace.models[model]]]
            try:
                baseline_shape = _describe(before, queries[model])
                if baseline_shape != relation[3]:
                    result.models[model] = ModelProbe(
                        "baseline_invalid",
                        "Baseline output schema differs from the registered catalog",
                        before_schema=baseline_shape,
                    )
                    continue
            except (duckdb.Error, UnsupportedProbe):
                result.models[model] = ModelProbe(
                    "baseline_invalid",
                    "Baseline SELECT cannot be validated against the empty registered schema",
                )
                continue
            try:
                proposed_shape = _describe(after, queries[model])
            except UnsupportedProbe:
                result.models[model] = ModelProbe(
                    "unsupported",
                    "Proposed output type or shape is outside the validated scope",
                    before_schema=baseline_shape,
                )
                continue
            except duckdb.BinderException:
                result.models[model] = ModelProbe(
                    "binding_failure",
                    "The proposed source/parent schema fails SELECT binding that succeeds in the baseline",
                    before_schema=baseline_shape,
                    build_failed=True,
                )
                continue
            except duckdb.Error:
                result.models[model] = ModelProbe(
                    "unsupported",
                    "Proposed DESCRIBE failed without an attributable binder failure",
                    before_schema=baseline_shape,
                )
                continue
            changes = []
            for i in range(max(len(baseline_shape), len(proposed_shape))):
                old = baseline_shape[i] if i < len(baseline_shape) else None
                new = proposed_shape[i] if i < len(proposed_shape) else None
                if old != new:
                    changes.append(
                        {
                            "position": i + 1,
                            "before": asdict(old) if old else None,
                            "after": asdict(new) if new else None,
                        }
                    )
            result.models[model] = ModelProbe(
                "schema_changed" if changes else "schema_unchanged",
                "Output column names or types changed; value/behavior compatibility is not established"
                if changes
                else "SELECT binds with the same output schema; values, constraints and behavior remain unverified",
                baseline_shape,
                proposed_shape,
                output_changes=changes,
            )
            _table(before, relation, baseline_shape)
            _table(after, relation, proposed_shape)
        if time.monotonic() >= deadline:
            raise UnsupportedProbe("Schema probe deadline exceeded during final binding")
        result.supported = True
        result.reason = (
            "Schema-only counterfactual binding completed; this is not a migration-safety verdict"
        )
    except (TimeoutError, UnsupportedProbe, duckdb.Error, ValueError, KeyError, RecursionError):
        result.reason = "Schema probe is unsupported, incomplete or exceeded its budget"
        for model in workspace.models:
            previous = result.models.get(model)
            result.models[model] = ModelProbe(
                "unsupported",
                result.reason,
                before_schema=previous.before_schema if previous else [],
                after_schema=previous.after_schema if previous else [],
            )
    finally:
        for timer in timers:
            timer.cancel()
        for con in connections:
            con.close()
    return result
