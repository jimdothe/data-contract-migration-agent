"""Bounded, read-only SQLite tools for natural-language query investigation.

This is a local-process safety boundary, not an OS sandbox. SQLite's page cache,
statement complexity, individual values, output and runtime are bounded here.
The standard library does not provide a per-connection *total* heap limit; a
separate resource-limited worker is needed for hostile multi-tenant workloads.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from difflib import get_close_matches
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from dcma.nlq.grounding import PublishedCatalog


class QueryError(ValueError):
    """A bounded database operation could not be completed."""


class QueryRejected(QueryError):
    """The requested operation is outside the read-only tool contract."""


class QueryTimeout(QueryError):
    """The database operation exceeded its wall-clock deadline."""


# Deliberately allow built-ins rather than trusting arbitrary extension/UDF names.
# No extension is loaded and extension loading remains disabled on every connection.
_FUNCTIONS = frozenset(
    [
        "abs",
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "avg",
        "ceil",
        "ceiling",
        "changes",
        "char",
        "coalesce",
        "concat",
        "concat_ws",
        "cos",
        "cosh",
        "count",
        "cume_dist",
        "date",
        "datetime",
        "degrees",
        "dense_rank",
        "exp",
        "first_value",
        "floor",
        "format",
        "glob",
        "group_concat",
        "hex",
        "if",
        "ifnull",
        "iif",
        "instr",
        "json",
        "json_array",
        "json_array_length",
        "json_error_position",
        "json_extract",
        "json_group_array",
        "json_group_object",
        "json_insert",
        "json_object",
        "json_patch",
        "json_pretty",
        "json_quote",
        "json_remove",
        "json_replace",
        "json_set",
        "json_type",
        "json_valid",
        "jsonb",
        "jsonb_array",
        "jsonb_extract",
        "jsonb_group_array",
        "jsonb_group_object",
        "jsonb_insert",
        "jsonb_object",
        "jsonb_patch",
        "jsonb_remove",
        "jsonb_replace",
        "jsonb_set",
        "julianday",
        "lag",
        "last_insert_rowid",
        "last_value",
        "lead",
        "length",
        "like",
        "likelihood",
        "likely",
        "ln",
        "log",
        "log10",
        "log2",
        "lower",
        "ltrim",
        "match",
        "max",
        "median",
        "min",
        "mod",
        "nth_value",
        "ntile",
        "nullif",
        "octet_length",
        "percent_rank",
        "percentile",
        "percentile_cont",
        "percentile_disc",
        "pi",
        "pow",
        "power",
        "printf",
        "quote",
        "radians",
        "random",
        "randomblob",
        "rank",
        "replace",
        "round",
        "row_number",
        "rtrim",
        "sign",
        "sin",
        "sinh",
        "soundex",
        "sqlite_compileoption_get",
        "sqlite_compileoption_used",
        "sqlite_source_id",
        "sqlite_version",
        "sqrt",
        "strftime",
        "string_agg",
        "substr",
        "substring",
        "sum",
        "tan",
        "tanh",
        "time",
        "timediff",
        "total",
        "total_changes",
        "trim",
        "trunc",
        "typeof",
        "unhex",
        "unicode",
        "unixepoch",
        "unlikely",
        "unistr",
        "unistr_quote",
        "upper",
        "zeroblob",
        "->",
        "->>",
    ]
)
_METADATA_PRAGMAS = frozenset({"table_xinfo", "foreign_key_list"})
_MAX_SQL_BYTES = 100_000
_MAX_CELL_BYTES = 1_048_576
_MAX_COLUMNS = 256


def _identifier(value: str) -> str:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise QueryRejected("Expected a non-empty database identifier without NUL characters")
    return '"' + value.replace('"', '""') + '"'


def _validate_select(sql: str) -> None:
    if not isinstance(sql, str) or not sql.strip() or "\x00" in sql:
        raise QueryRejected("Expected a non-empty SQL SELECT statement without NUL characters")
    if len(sql.encode("utf-8")) > _MAX_SQL_BYTES:
        raise QueryRejected(f"SQL exceeds {_MAX_SQL_BYTES} bytes")
    try:
        statements = [node for node in sqlglot.parse(sql, read="sqlite") if node is not None]
    except (SqlglotError, RecursionError, ValueError) as exc:
        raise QueryRejected(f"SQL could not be parsed as SQLite: {exc}") from exc
    if len(statements) != 1 or not isinstance(statements[0], (exp.Select, exp.SetOperation)):
        raise QueryRejected("Only one SELECT or WITH ... SELECT statement is allowed")
    prohibited = tuple(
        node_type
        for name in (
            "DDL",
            "DML",
            "Pragma",
            "Attach",
            "Detach",
            "Command",
            "Into",
            "Copy",
            "Transaction",
            "Commit",
            "Rollback",
            "Use",
            "Set",
            "Lock",
        )
        if (node_type := getattr(exp, name, None)) is not None
    )
    if any(isinstance(node, prohibited) for node in statements[0].walk()):
        raise QueryRejected("Writes, administrative operations and SELECT INTO are not allowed")


def _json_value(value):
    if isinstance(value, bytes):
        return {"type": "blob", "hex": value.hex()}
    if isinstance(value, float) and not math.isfinite(value):
        return {"type": "float", "value": str(value)}
    return value


class SQLiteDatabase:
    """Open a new engine-enforced read-only connection for each tool invocation.

    Results are previews: truncation is explicit, and callers must not treat a
    preview as the complete result used by an accuracy evaluator. Binary values
    and non-finite floats use tagged JSON objects instead of lossy coercions.
    """

    def __init__(
        self,
        path: Path,
        timeout: float = 5.0,
        max_rows: int = 100,
        max_result_bytes: int = 65_536,
        max_metadata_bytes: int | None = None,
        catalog: PublishedCatalog | None = None,
    ):
        self.path = Path(path).resolve(strict=True)
        if not self.path.is_file():
            raise QueryRejected("SQLite path must identify an existing file")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not 0 < timeout <= 30
        ):
            raise QueryRejected("timeout must be greater than zero and at most 30 seconds")
        if (
            isinstance(max_rows, bool)
            or not isinstance(max_rows, int)
            or not 1 <= max_rows <= 1_000_000
        ):
            raise QueryRejected("max_rows must be an integer between 1 and 1000000")
        if (
            isinstance(max_result_bytes, bool)
            or not isinstance(max_result_bytes, int)
            or not 1 <= max_result_bytes <= 67_108_864
        ):
            raise QueryRejected("max_result_bytes must be between 1 and 67108864")
        self.timeout = float(timeout)
        self.max_rows = max_rows
        self.max_result_bytes = max_result_bytes
        if max_metadata_bytes is None:
            max_metadata_bytes = max_result_bytes
        if (
            isinstance(max_metadata_bytes, bool)
            or not isinstance(max_metadata_bytes, int)
            or not 1 <= max_metadata_bytes <= 67_108_864
        ):
            raise QueryRejected("max_metadata_bytes must be between 1 and 67108864")
        self.max_metadata_bytes = max_metadata_bytes
        if catalog is not None and not isinstance(catalog, PublishedCatalog):
            raise TypeError("catalog must be a verified PublishedCatalog or None")
        self.catalog = catalog

    @contextmanager
    def _connect(
        self,
        *,
        metadata: bool = False,
        timeout_seconds: float | None = None,
        internal_casefold: bool = False,
    ) -> Iterator[tuple[sqlite3.Connection, float]]:
        operation_timeout = self._operation_timeout(timeout_seconds)
        deadline = time.monotonic() + operation_timeout
        expired = threading.Event()
        con = None
        timer = None

        def authorize(action, arg1, arg2, database, _trigger):
            if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_RECURSIVE):
                return sqlite3.SQLITE_OK
            # COUNT(*) / rowid optimizations report an empty column and no DB name.
            # ATTACH is disabled and no temp tables can be created on this connection.
            if action == sqlite3.SQLITE_READ and (
                database == "main" or (database is None and arg2 == "")
            ):
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_FUNCTION:
                function = (arg2 or "").lower()
                if function in _FUNCTIONS or (internal_casefold and function == "_dcma_casefold"):
                    return sqlite3.SQLITE_OK
            if (
                metadata
                and action == sqlite3.SQLITE_PRAGMA
                and (arg1 or "").lower() in _METADATA_PRAGMAS
                and database == "main"
            ):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        try:
            # Path.as_uri escapes ?, # and other URI metacharacters in real filenames.
            con = sqlite3.connect(
                self.path.as_uri() + "?mode=ro",
                uri=True,
                timeout=min(operation_timeout, 1.0),
                isolation_level=None,
            )
            con.enable_load_extension(False)
            if internal_casefold:
                con.create_function(
                    "_dcma_casefold",
                    1,
                    lambda value: value.casefold() if isinstance(value, str) else None,
                    deterministic=True,
                )
            con.execute("PRAGMA query_only=ON")
            con.execute("PRAGMA trusted_schema=OFF")
            con.execute("PRAGMA cache_size=-2048")
            con.execute("PRAGMA mmap_size=0")
            con.execute("PRAGMA temp_store=FILE")
            for limit, value in (
                (sqlite3.SQLITE_LIMIT_LENGTH, _MAX_CELL_BYTES),
                (sqlite3.SQLITE_LIMIT_SQL_LENGTH, _MAX_SQL_BYTES),
                (sqlite3.SQLITE_LIMIT_COLUMN, 1024),
                (sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 100),
                (sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 50),
                (sqlite3.SQLITE_LIMIT_VDBE_OP, 250_000),
                (sqlite3.SQLITE_LIMIT_ATTACHED, 0),
                (sqlite3.SQLITE_LIMIT_LIKE_PATTERN_LENGTH, 1000),
                (sqlite3.SQLITE_LIMIT_WORKER_THREADS, 0),
            ):
                con.setlimit(limit, value)

            def interrupt():
                expired.set()
                try:
                    con.interrupt()
                except sqlite3.Error:
                    pass

            con.set_authorizer(authorize)
            con.set_progress_handler(lambda: int(time.monotonic() >= deadline), 1000)
            timer = threading.Timer(max(0, deadline - time.monotonic()), interrupt)
            timer.daemon = True
            timer.start()
            yield con, deadline
            if expired.is_set() or time.monotonic() >= deadline:
                raise QueryTimeout("SQLite operation exceeded its deadline")
        except sqlite3.Error as exc:
            if expired.is_set() or time.monotonic() >= deadline:
                raise QueryTimeout("SQLite operation exceeded its deadline") from exc
            if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_AUTH or any(
                text in str(exc).lower() for text in ("not authorized", "prohibited", "readonly")
            ):
                raise QueryRejected(f"SQLite rejected the operation: {exc}") from exc
            raise QueryError(f"SQLite query failed: {exc}") from exc
        except MemoryError as exc:
            raise QueryError("SQLite statement exceeded its complexity or memory limit") from exc
        finally:
            if timer is not None:
                timer.cancel()
                timer.join()
            if con is not None:
                con.close()

    @staticmethod
    def _require_table(con: sqlite3.Connection, table: str) -> None:
        _identifier(table)
        if (
            con.execute(
                "SELECT 1 FROM main.sqlite_schema WHERE name=? AND type IN ('table', 'view')",
                (table,),
            ).fetchone()
            is None
        ):
            raise QueryRejected("Unknown table or view")

    def _operation_timeout(self, timeout_seconds: float | None) -> float:
        if timeout_seconds is None:
            return self.timeout
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
        ):
            raise QueryRejected("timeout_seconds must be a finite positive number")
        if timeout_seconds <= 0:
            raise QueryTimeout("The caller's operation deadline has expired")
        return min(float(timeout_seconds), self.timeout)

    def list_tables(self, *, timeout_seconds: float | None = None) -> dict:
        with self._connect(timeout_seconds=timeout_seconds) as (con, _deadline):
            cursor = con.execute(
                "SELECT name, type FROM main.sqlite_schema "
                "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
            tables = []
            size = 2
            for row in cursor:
                table = {"name": row[0], "type": row[1]}
                size += len(json.dumps(table, ensure_ascii=False).encode("utf-8")) + 2
                if size > self.max_metadata_bytes:
                    raise QueryError("Table metadata exceeds the configured output byte budget")
                if len(tables) >= 1000:
                    raise QueryError("Database has more than the supported 1000 tables/views")
                tables.append(table)
            return {"tables": tables}

    def describe_table(self, table: str, *, timeout_seconds: float | None = None) -> dict:
        with self._connect(metadata=True, timeout_seconds=timeout_seconds) as (con, deadline):
            self._require_table(con, table)
            columns = []
            foreign_keys = []
            result = {"table": table, "columns": columns, "foreign_keys": foreign_keys}
            size = len(json.dumps(result, ensure_ascii=False).encode("utf-8"))

            def append_bounded(collection: list, item: dict) -> None:
                nonlocal size
                size += len(json.dumps(item, ensure_ascii=False).encode("utf-8")) + 2
                if size > self.max_metadata_bytes:
                    raise QueryError("Column metadata exceeds the configured output byte budget")
                collection.append(item)

            for _cid, name, data_type, not_null, default, pk, hidden in con.execute(
                f"PRAGMA main.table_xinfo({_identifier(table)})"
            ):
                append_bounded(
                    columns,
                    {
                        "name": name,
                        "type": data_type,
                        # SQLite's declared NOT NULL flag; PK position is supplied separately.
                        "nullable": not bool(not_null),
                        "primary_key_position": pk,
                        "default": default,
                        "hidden": hidden,
                    },
                )
            for (
                key_id,
                seq,
                target,
                source_column,
                target_column,
                on_update,
                on_delete,
                match,
            ) in con.execute(f"PRAGMA main.foreign_key_list({_identifier(table)})"):
                append_bounded(
                    foreign_keys,
                    {
                        "id": key_id,
                        "sequence": seq,
                        "table": target,
                        "from": source_column,
                        "to": target_column,
                        "on_update": on_update,
                        "on_delete": on_delete,
                        "match": match,
                    },
                )
            if self.catalog is not None:
                result = self.catalog.enrich(
                    result, runtime_identifiers=self._runtime_identifiers(con, deadline)
                )
                if (
                    len(json.dumps(result, ensure_ascii=False).encode("utf-8"))
                    > self.max_metadata_bytes
                ):
                    raise QueryError("Enriched metadata exceeds the configured output byte budget")
            return result

    def _runtime_identifiers(self, con: sqlite3.Connection, deadline: float) -> dict[str, set[str]]:
        """Verify all hint endpoints against actual objects, not publisher-only names."""
        result = {}
        size = 0
        for (name,) in con.execute(
            "SELECT name FROM main.sqlite_schema WHERE type IN ('table', 'view') "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ):
            if time.monotonic() >= deadline:
                raise QueryTimeout("Schema identifier verification exceeded its deadline")
            if len(result) >= 1000:
                raise QueryError("Too many tables to verify publisher relationships")
            columns = set()
            size += len(name.encode("utf-8"))
            for row in con.execute(f"PRAGMA main.table_xinfo({_identifier(name)})"):
                size += len(row[1].encode("utf-8"))
                if size > self.max_metadata_bytes:
                    raise QueryError("Runtime identifier metadata exceeds its byte budget")
                columns.add(row[1])
            result[name] = columns
        return result

    @staticmethod
    def _unknown_column(column: str, schema: dict) -> QueryRejected:
        names = [item["name"] for item in schema["columns"]]
        close = get_close_matches(str(column), names, n=5, cutoff=0.25)
        suggestions = close or names[:5]
        rendered = ", ".join(_identifier(name) for name in suggestions if len(name) <= 100)
        return QueryRejected(
            "Unknown column " + repr(str(column)[:80]) + ". Valid column hints: " + rendered
        )

    def sample_values(
        self, table: str, column: str, limit: int = 5, *, timeout_seconds: float | None = None
    ) -> dict:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
            raise QueryRejected("Sample limit must be an integer between 1 and 20")
        _identifier(column)
        deadline = time.monotonic() + self._operation_timeout(timeout_seconds)
        schema = self.describe_table(table, timeout_seconds=deadline - time.monotonic())
        if column not in {item["name"] for item in schema["columns"]}:
            raise self._unknown_column(column, schema)
        preview = self.execute(
            f"SELECT DISTINCT {_identifier(column)} FROM {_identifier(table)} LIMIT {limit + 1}",
            timeout_seconds=deadline - time.monotonic(),
        )
        values = [row[0] for row in preview["rows"][:limit]]
        return {
            "table": table,
            "column": column,
            "values": values,
            "truncated": preview["truncated"] or len(preview["rows"]) > limit,
            "warning": "Bounded unordered distinct sample; not a complete value inventory.",
        }

    def lookup_values(
        self,
        table: str,
        column: str,
        term: str | float | None,
        limit: int = 5,
        *,
        timeout_seconds: float | None = None,
    ) -> dict:
        """Return original scalar cells, exact first then Unicode casefold equality.

        Parameters are bound, never interpolated. A casefold scan can time out on
        large columns; it is not silently replaced by an unrepresentative sample.
        No fuzzy substitutions or invented normalized cell values are returned.
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 20:
            raise QueryRejected("Lookup limit must be an integer between 1 and 20")
        _identifier(column)
        if (
            isinstance(term, bool)
            or not isinstance(term, (str, int, float, type(None)))
            or (isinstance(term, str) and len(term.encode("utf-8")) > 1024)
            or (isinstance(term, float) and not math.isfinite(term))
            or (type(term) is int and not -(2**63) <= term < 2**63)
        ):
            raise QueryRejected("Lookup term must be a bounded finite SQLite scalar")
        deadline = time.monotonic() + self._operation_timeout(timeout_seconds)
        schema = self.describe_table(table, timeout_seconds=deadline - time.monotonic())
        if column not in {item["name"] for item in schema["columns"]}:
            raise self._unknown_column(column, schema)
        relation, col = _identifier(table), _identifier(column)
        preview = self._query(
            f"SELECT DISTINCT {col} FROM {relation} WHERE {col} COLLATE BINARY IS ? "
            f"ORDER BY {col} COLLATE BINARY LIMIT ?",
            parameters=(term, limit + 1),
            timeout_seconds=deadline - time.monotonic(),
        )
        mode = "exact"
        if not preview["rows"] and not preview["truncated"] and isinstance(term, str):
            preview = self._query(
                f"SELECT DISTINCT {col} FROM {relation} WHERE _dcma_casefold({col}) = ? "
                f"ORDER BY {col} COLLATE BINARY LIMIT ?",
                parameters=(term.casefold(), limit + 1),
                timeout_seconds=deadline - time.monotonic(),
                internal_casefold=True,
            )
            mode = "casefold"
        result = {
            "table": table,
            "column": column,
            "term": term,
            "match_mode": mode,
            "values": [row[0] for row in preview["rows"][:limit]],
            "truncated": preview["truncated"] or len(preview["rows"]) > limit,
        }
        while (
            len(json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8"))
            > self.max_result_bytes
        ):
            if not result["values"]:
                raise QueryError("Lookup metadata exceeds the configured output byte budget")
            result["values"].pop()
            result["truncated"] = True
        return result

    def validate_sql(self, sql: str, *, timeout_seconds: float | None = None) -> dict:
        """Compile a query without running it; validity is not answer correctness."""
        started = time.monotonic()
        try:
            timeout = self._operation_timeout(timeout_seconds)
            _validate_select(sql)
            with self._connect(timeout_seconds=timeout - (time.monotonic() - started)) as (con, _):
                con.execute("EXPLAIN QUERY PLAN " + sql).fetchone()
            return {"valid": True, "error_code": None, "error": None, "suggestions": []}
        except QueryError as exc:
            message = re.sub(r"\x1b\[[0-9;]*m", "", str(exc)).replace(str(self.path), "<database>")[
                :600
            ]
            code = "QUERY_REJECTED" if isinstance(exc, QueryRejected) else "SQLITE_ERROR"
            if isinstance(exc, QueryTimeout):
                code = "TIMEOUT"
            elif "no such column" in message:
                code = "UNKNOWN_COLUMN"
            elif "no such table" in message:
                code = "UNKNOWN_TABLE"
            elif "no such function" in message:
                code = "UNKNOWN_FUNCTION"
            elif "syntax" in message.lower() or "could not be parsed" in message:
                code = "SQL_SYNTAX"
            suggestions = []
            if code in {"UNKNOWN_COLUMN", "UNKNOWN_TABLE"}:
                try:
                    remaining = self.timeout - (time.monotonic() - started)
                    if timeout_seconds is not None:
                        remaining = min(remaining, timeout_seconds - (time.monotonic() - started))
                    suggestions = self._validation_hints(sql, message, remaining)
                except (QueryError, SqlglotError, TypeError, KeyError):
                    pass
            if code == "SQL_SYNTAX":
                suggestions = [
                    "Quote exact SQLite identifiers with double quotes, including spaces and leading digits.",
                    "Use SQLite syntax; do not invent normalized column names or non-SQLite date intervals.",
                ]
            return {
                "valid": False,
                "error_code": code,
                "error": message,
                "suggestions": suggestions,
            }

    def _validation_hints(self, sql: str, error: str, timeout: float) -> list[str]:
        deadline = time.monotonic() + self._operation_timeout(timeout)
        parsed = sqlglot.parse_one(sql, read="sqlite")
        aliases = {table.alias_or_name: table.name for table in parsed.find_all(exp.Table)}
        missing = error.rsplit(":", 1)[-1].strip()
        tables = self.list_tables(timeout_seconds=deadline - time.monotonic())["tables"]
        actual_tables = {table["name"] for table in tables}
        if "no such table" in error:
            return [
                "Available table: " + _identifier(name)
                for name in get_close_matches(missing, sorted(actual_tables), n=5, cutoff=0.1)
            ]
        qualifier, _, column = missing.rpartition(".")
        column = column or missing
        target = aliases.get(qualifier)
        candidates = (
            [target]
            if target in actual_tables
            else [name for name in aliases.values() if name in actual_tables][:8]
        )
        suggestions = []
        for table in dict.fromkeys(candidates):
            schema = self.describe_table(table, timeout_seconds=deadline - time.monotonic())
            names = [item["name"] for item in schema["columns"]]
            for name in get_close_matches(column, names, n=3, cutoff=0.25):
                hint = "Verified identifier: " + _identifier(table) + "." + _identifier(name)
                if len(hint) <= 200:
                    suggestions.append(hint)
        return suggestions[:5] or [
            "Check column ownership, CTE projection names and exact quoted identifiers."
        ]

    def execute(self, sql: str, *, timeout_seconds: float | None = None) -> dict:
        return self._query(sql, timeout_seconds=timeout_seconds)

    def _query(
        self,
        sql: str,
        *,
        parameters: tuple = (),
        timeout_seconds: float | None = None,
        internal_casefold: bool = False,
    ) -> dict:
        start = time.monotonic()
        timeout = self._operation_timeout(timeout_seconds)
        _validate_select(sql)
        with self._connect(
            timeout_seconds=timeout - (time.monotonic() - start),
            internal_casefold=internal_casefold,
        ) as (con, deadline):
            cursor = con.execute(sql, parameters)
            columns = [item[0] for item in cursor.description or []]
            if len(columns) > _MAX_COLUMNS:
                raise QueryRejected(f"Query returns more than {_MAX_COLUMNS} columns")
            used_bytes = len(
                json.dumps({"columns": columns, "rows": []}, ensure_ascii=False).encode("utf-8")
            )
            if used_bytes > self.max_result_bytes:
                raise QueryError("Column metadata exceeds the configured output byte budget")
            rows = []
            truncated = False
            while True:
                if time.monotonic() >= deadline:
                    raise QueryTimeout("SQLite operation exceeded its deadline")
                row = cursor.fetchone()
                if row is None:
                    break
                values = [_json_value(value) for value in row]
                row_bytes = len(
                    json.dumps(values, ensure_ascii=False, allow_nan=False).encode("utf-8")
                )
                if len(rows) >= self.max_rows or used_bytes + row_bytes + 2 > self.max_result_bytes:
                    truncated = True
                    break
                rows.append(values)
                used_bytes += row_bytes + 2
            return {
                "columns": columns,
                "rows": rows,
                "truncated": truncated,
                "elapsed_ms": round((time.monotonic() - start) * 1000, 3),
            }
