"""Narrow database capabilities. No caller-supplied SQL is accepted."""

from __future__ import annotations

import hashlib
import json
import threading
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote, urlparse

import duckdb
import psycopg


def identifier(value: str) -> str:
    if not value or "\x00" in value:
        raise ValueError("Invalid database identifier")
    return '"' + value.replace('"', '""') + '"'


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Database:
    """Open a new bounded, read-only connection per operation.

    Profiling returns counts, never raw customer values. A bounded sample cannot
    establish absence of nulls across an entire source.
    """

    def __init__(self, connection: str, sample_rows: int = 10000, timeout: float = 5):
        self._connection = connection
        self.sample_rows = min(max(sample_rows, 1), 100000)
        self.timeout = timeout
        parsed = urlparse(connection)
        if parsed.scheme == "duckdb":
            if parsed.netloc or parsed.query or parsed.fragment:
                raise ValueError("Use duckdb:///absolute/path.duckdb without URL options")
            self.kind = "duckdb"
            self.path = Path(unquote(parsed.path)).resolve(strict=True)
        elif parsed.scheme in ("postgres", "postgresql"):
            self.kind = "postgres"
            self.path = None
        else:
            raise ValueError("Supported connections are duckdb:///... and postgresql://...")

    @contextmanager
    def connect(self):
        if self.kind == "duckdb":
            con = duckdb.connect(
                str(self.path),
                read_only=True,
                config={"enable_external_access": False, "threads": 1, "memory_limit": "512MB"},
            )
            timer = threading.Timer(self.timeout, con.interrupt)
            timer.start()
            try:
                yield con
            finally:
                timer.cancel()
                con.close()
        else:
            # Always override connection-string options that could remove safeguards.
            with psycopg.connect(
                self._connection,
                connect_timeout=max(1, int(self.timeout)),
                options=f"-c default_transaction_read_only=on -c statement_timeout={int(self.timeout * 1000)}",
            ) as con:
                con.execute("SET TRANSACTION READ ONLY")
                yield con

    def columns(self, schema: str, table: str) -> list[dict]:
        placeholder = "?" if self.kind == "duckdb" else "%s"
        sql = (
            "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
            f"WHERE table_schema={placeholder} AND table_name={placeholder} ORDER BY ordinal_position"
        )
        with self.connect() as con:
            rows = con.execute(sql, (schema, table)).fetchall()
        if not rows:
            raise ValueError("Source relation is missing or inaccessible")
        return [{"name": n, "type": t, "nullable": null == "YES"} for n, t, null in rows]

    def profile(self, schema: str, table: str, column: str) -> dict:
        if column not in {c["name"] for c in self.columns(schema, table)}:
            raise ValueError("Source column is missing")
        relation = f"{identifier(schema)}.{identifier(table)}"
        col = identifier(column)
        with self.connect() as con:
            count, nulls = con.execute(
                f"SELECT COUNT(*), COUNT(*) - COUNT({col}) FROM "
                f"(SELECT {col} FROM {relation} LIMIT {self.sample_rows}) AS bounded_sample"
            ).fetchone()
        return {
            "sample_rows": count,
            "null_rows": nulls,
            "limit": self.sample_rows,
            "complete_scan": count < self.sample_rows,
            "warning": "Bounded unordered sample; no claim about unsampled or future rows.",
        }

    def check_not_null(self, schema: str, table: str, column: str) -> dict:
        """Check the current relation's NULL predicate without returning source rows.

        Unlike ``profile``, completed absence requires inspecting all current rows
        (or an equivalent database plan). A found NULL can short-circuit. Each
        metadata/query operation retains ``connect``'s read-only and resource
        bounds; timeout or resource failure is unknown, never evidence of absence.
        """
        relation = f"{identifier(schema)}.{identifier(table)}"
        col = identifier(column)
        result = {
            "check": "not_null",
            "method": "exists_null",
            "scope": "current_source",
            "complete": False,
            "has_null": None,
            "null_rows_lower_bound": None,
            "current_rows_satisfy_not_null": None,
            "error_code": None,
            "warning": (
                "Checks only the current relation at query time; not future ingestion, "
                "external consumers or migration approval. The NULL count is a lower "
                "bound, not a total. A found NULL may short-circuit; completed absence "
                "covers all current rows. Timeout or resource failure remains unknown."
            ),
        }

        def incomplete(exc: Exception) -> dict:
            result["error_code"] = (
                "QUERY_TIMEOUT"
                if isinstance(
                    exc, (TimeoutError, duckdb.InterruptException, psycopg.errors.QueryCanceled)
                )
                else "CHECK_FAILED"
            )
            return result

        try:
            columns = self.columns(schema, table)
        except Exception as exc:  # noqa: BLE001 -- database errors may include secrets or paths
            return incomplete(exc)
        if column not in {item["name"] for item in columns}:
            raise ValueError("Source column is missing")
        try:
            with self.connect() as con:
                row = con.execute(
                    f"SELECT EXISTS(SELECT 1 FROM {relation} WHERE {col} IS NULL LIMIT 1)"
                ).fetchone()
            if row is None or len(row) != 1 or type(row[0]) is not bool:
                raise ValueError("Invalid NULL-check response")
        except Exception as exc:  # noqa: BLE001 -- fail closed without raw database diagnostics
            return incomplete(exc)
        has_null = row[0]
        result.update(
            complete=True,
            has_null=has_null,
            null_rows_lower_bound=int(has_null),
            current_rows_satisfy_not_null=not has_null,
        )
        return result

    def fingerprint(self, metadata: dict) -> str:
        if self.path:
            return sha256_file(self.path)
        # PostgreSQL has no portable content hash. Explicitly a metadata fingerprint.
        return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
