"""Internal snapshot-value checks for signed integer widening, never a public SQL tool.

Registered compiled SELECTs are independently allowlist-validated, inlined, and
executed only through the existing bounded read-only adapter. Only a difference
boolean leaves the database; customer rows, arbitrary SQL and DDL are not exposed.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Literal

import duckdb
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import build_scope

from dcma.contracts import ChangeRequest
from dcma.schema_probe import (
    ProbeResult,
    UnsupportedProbe,
    _describe,
    _key,
    _relations,
    _select,
    _type,
)
from dcma.workspace import Workspace

Status = Literal["equal", "changed", "incomplete", "unsupported", "baseline_invalid", "independent"]
_SIGNED = {"TINYINT": 0, "SMALLINT": 1, "INT": 2, "BIGINT": 3, "INT128": 4}


@dataclass
class ModelValueProbe:
    status: Status
    reason: str
    difference_exists: bool | None = None
    completed: bool = False


@dataclass
class ValueProbeResult:
    supported: bool
    reason: str
    models: dict[str, ModelValueProbe]
    manifest_sha256: str
    catalog_sha256: str
    database_sha256: str
    request_sha256: str
    compiled_sql_sha256: dict[str, str] = field(default_factory=dict)
    method: str = "registered_select_signed_widening_except_all"
    customer_database_writes: bool = False
    raw_values_returned: bool = False
    limitations: tuple[str, ...] = (
        "Equality covers complete current query-result multisets, including NULLs and duplicates, while ignoring row order.",
        "Only unchanged or losslessly widened signed-integer output types are eligible; other output contracts remain unverified.",
        "A current-snapshot value check does not establish future values, external-consumer compatibility or production migration safety.",
        "Registered SQL can contain sensitive business logic; no SQL text or customer rows are returned by this tool.",
        "Adapter cancellation and process-local deadlines are not a hostile-process sandbox.",
    )

    def to_dict(self) -> dict:
        return asdict(self)


def _request_hash(request):
    return hashlib.sha256(json.dumps(request.model_dump(), sort_keys=True).encode()).hexdigest()


def _eligible_shape(model):
    if model.status not in {"schema_unchanged", "schema_changed"} or model.build_failed:
        return False
    if not model.before_schema or len(model.before_schema) != len(model.after_schema):
        return False
    for old, new in zip(model.before_schema, model.after_schema, strict=True):
        if old.name != new.name:
            return False
        before, after = _type(old.type), _type(new.type)
        if before != after and (
            before not in _SIGNED or after not in _SIGNED or _SIGNED[after] <= _SIGNED[before]
        ):
            return False
    return True


def _expanded_sql(workspace, request, relations, uids, source, *, proposed, hashes, deadline):
    """Inline only registered physical model nodes; retain CTE and local aliases."""
    models_by_key = {uids[uid]: name for name, uid in workspace.models.items()}
    source_uid, _ = workspace.source(request)
    target = uids[source_uid]
    memo, active = {}, set()

    def expand(name):
        if time.monotonic() >= deadline:
            raise TimeoutError
        if name in memo:
            query, leaves = memo[name]
            return query.copy(), set(leaves)
        if name in active:
            raise UnsupportedProbe("Cyclic registered model inlining")
        active.add(name)
        try:
            compiled = workspace.read_model(name)["compiled_sql"]
            digest = hashlib.sha256(compiled.encode()).hexdigest()
            if name in hashes and hashes[name] != digest:
                raise UnsupportedProbe("Compiled SQL changed between baseline/proposed reads")
            hashes[name] = digest
            normalized, _ = _select(compiled, relations)
            expanded_bytes = len(normalized.encode())
            tree = sqlglot.parse_one(normalized, read="duckdb")
            scope = build_scope(tree)
            if scope is None:
                raise UnsupportedProbe("Unsupported registered SELECT scope")
            leaves = set()
            for current in scope.traverse():
                for _alias, table in current.selected_sources.values():
                    if not isinstance(table, exp.Table) or not isinstance(
                        table.this, exp.Identifier
                    ):
                        # Safe literal generators were already validated by _select.
                        continue
                    key = _key(table.catalog, table.db, table.name)
                    if key not in relations and table.catalog == "memory":
                        key = _key("", table.db, table.name)
                    if key not in relations:
                        raise UnsupportedProbe("Unregistered relation after normalization")
                    if set(table.args) - {"this", "db", "catalog", "alias", "pivots"}:
                        raise UnsupportedProbe("Unsupported physical relation arguments")
                    alias_name = table.alias_or_name
                    alias = table.args.get("alias")
                    alias = (
                        alias.copy()
                        if alias is not None
                        else exp.TableAlias(this=exp.to_identifier(table.name, quoted=True))
                    )
                    for column in current.columns:
                        if column.table.lower() == alias_name.lower():
                            column.set("catalog", None)
                            column.set("db", None)
                    pivots = [pivot.copy() for pivot in table.args.get("pivots") or []]
                    if key in models_by_key:
                        child, raw_sources = expand(models_by_key[key])
                        expanded_bytes += len(child.sql(dialect="duckdb").encode())
                        if expanded_bytes > 1024 * 1024:
                            raise UnsupportedProbe("Registered model expansion exceeds its limit")
                        replacement = exp.Subquery(this=child, alias=alias)
                        if pivots:
                            replacement.set("pivots", pivots)
                        table.replace(replacement)
                        leaves.update(raw_sources)
                    else:
                        leaves.add(key)
                        table.set("catalog", None)
                        if proposed and key == target:
                            raw_alias = "__dcma_raw_source"
                            expressions = []
                            for column in source["columns"]:
                                value = exp.column(column["name"], table=raw_alias, quoted=True)
                                if column["name"] == request.column:
                                    value = exp.Cast(
                                        this=value,
                                        to=exp.DataType.build("BIGINT", dialect="duckdb"),
                                    )
                                expressions.append(exp.alias_(value, column["name"], quoted=True))
                            raw = exp.Table(
                                this=table.this.copy(),
                                db=table.args["db"].copy(),
                                alias=exp.TableAlias(
                                    this=exp.to_identifier(raw_alias, quoted=True)
                                ),
                            )
                            projected = exp.Select(expressions=expressions).from_(raw)
                            expanded_bytes += len(projected.sql(dialect="duckdb").encode())
                            if expanded_bytes > 1024 * 1024:
                                raise UnsupportedProbe(
                                    "Source projection expansion exceeds its limit"
                                )
                            replacement = exp.Subquery(this=projected, alias=alias)
                            if pivots:
                                replacement.set("pivots", pivots)
                            table.replace(replacement)
            if len(tree.sql(dialect="duckdb").encode()) > 1024 * 1024:
                raise UnsupportedProbe("Inlined SELECT exceeds its limit")
            memo[name] = (tree.copy(), set(leaves))
            return tree, leaves
        finally:
            active.remove(name)

    return expand


def _comparison(before, after):
    # Materialized CTEs evaluate each registered transformation once. EXCEPT ALL
    # retains NULL and duplicate multiplicity; eligible common types are lossless.
    return (
        'WITH "__dcma_before" AS MATERIALIZED (' + before + "), "
        '"__dcma_after" AS MATERIALIZED (' + after + ") "
        "SELECT EXISTS(SELECT 1 FROM ("
        '(SELECT * FROM "__dcma_before" EXCEPT ALL SELECT * FROM "__dcma_after") '
        "UNION ALL "
        '(SELECT * FROM "__dcma_after" EXCEPT ALL SELECT * FROM "__dcma_before")'
        ') AS "__dcma_difference")'
    )


def _guard_opaque_objects(con, inputs):
    # Persistent user macros can also shadow unqualified introspection calls.
    if (
        con.execute(
            "SELECT internal FROM system.main.duckdb_functions() WHERE internal IS NOT TRUE LIMIT 1"
        ).fetchone()
        is not None
    ):
        raise UnsupportedProbe("Persistent custom functions or macros make SQL closure unverified")
    tables = {
        (schema.lower(), table.lower())
        for schema, table in con.execute(
            "SELECT schema_name, table_name FROM system.main.duckdb_tables()"
        ).fetchall()
    }
    if any((key[1], key[2]) not in tables for key in inputs):
        raise UnsupportedProbe("A raw registered relation is not a verified base table")


def probe_widening_values(
    workspace: Workspace,
    request: ChangeRequest,
    *,
    schema_result: ProbeResult,
    timeout_seconds: float = 15,
) -> ValueProbeResult:
    """Compare eligible current-snapshot widening outputs without returning rows.

    No cached proof is reused. The caller must also recheck final assessment
    freshness before presenting a decision. Unknown/incomplete is never equal.
    """
    if (
        type(timeout_seconds) not in (int, float)
        or not math.isfinite(timeout_seconds)
        or not 0 < timeout_seconds <= 60
    ):
        raise ValueError("Value probe deadline must be finite and in (0,60] seconds")
    result = ValueProbeResult(
        supported=False,
        reason="Value probe is unsupported or incomplete",
        models={},
        manifest_sha256=workspace.manifest_hash,
        catalog_sha256=workspace.catalog_hash,
        database_sha256=workspace.database_hash,
        request_sha256=_request_hash(request),
    )
    deadline = time.monotonic() + timeout_seconds
    if getattr(workspace, "deadline", None) is not None:
        deadline = min(deadline, workspace.deadline)
    try:
        if workspace.database_hash is None or time.monotonic() >= deadline:
            raise TimeoutError
        if (
            workspace.project.dialect != "duckdb"
            or workspace.project.database.kind != "duckdb"
            or request.kind != "type"
            or _type(request.new_type) != "BIGINT"
        ):
            raise UnsupportedProbe("Only signed source integer widening to BIGINT is supported")
        if (
            not schema_result.supported
            or schema_result.engine_version != duckdb.__version__
            or schema_result.manifest_sha256 != result.manifest_sha256
            or schema_result.catalog_sha256 != result.catalog_sha256
            or schema_result.database_sha256 != result.database_sha256
            or schema_result.request_sha256 != result.request_sha256
            or set(schema_result.models) != set(workspace.models)
        ):
            raise UnsupportedProbe(
                "Schema proof does not match the registered snapshot and request"
            )
        workspace.validate_snapshot(deadline=deadline)
        source = workspace.validate_source(request, deadline=deadline)
        if _type(source["column"]["type"]) not in {"TINYINT", "SMALLINT", "INT"}:
            raise UnsupportedProbe("Source widening is not in the validated signed integer domain")
        relations, uids = _relations(workspace)
        target = uids[source["source_id"]]
        before = _expanded_sql(
            workspace,
            request,
            relations,
            uids,
            source,
            proposed=False,
            hashes=result.compiled_sql_sha256,
            deadline=deadline,
        )
        after = _expanded_sql(
            workspace,
            request,
            relations,
            uids,
            source,
            proposed=True,
            hashes=result.compiled_sql_sha256,
            deadline=deadline,
        )
        for name in workspace.models:
            if time.monotonic() >= deadline:
                raise TimeoutError
            evidence = schema_result.models[name]
            if not _eligible_shape(evidence):
                status = (
                    "baseline_invalid" if evidence.status == "baseline_invalid" else "unsupported"
                )
                result.models[name] = ModelValueProbe(
                    status,
                    "Schema evidence is not eligible for a lossless integer output comparison",
                )
                continue
            try:
                baseline, inputs = before(name)
                proposed, proposed_inputs = after(name)
                if inputs != proposed_inputs:
                    raise UnsupportedProbe("Counterfactual raw-source scope differs")
                if len({key[0] for key in inputs}) > 1:
                    raise UnsupportedProbe(
                        "Multiple logical source catalogs cannot be rebound to one local connection"
                    )
                sql = _comparison(baseline.sql(dialect="duckdb"), proposed.sql(dialect="duckdb"))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                with workspace.project.database.connect(deadline=deadline) as con:
                    # Connection-local guard: never spill customer intermediate
                    # values to temporary disk storage during this internal check.
                    con.execute("SET max_temp_directory_size='0B'")
                    timer = threading.Timer(remaining, con.interrupt)
                    timer.start()
                    try:
                        _guard_opaque_objects(con, inputs)
                        if target not in inputs:
                            result.models[name] = ModelValueProbe(
                                "independent",
                                "Validated registered SQL closure does not read the changed source",
                                completed=True,
                            )
                            continue
                        if (
                            _describe(con, baseline.sql(dialect="duckdb")) != evidence.before_schema
                            or _describe(con, proposed.sql(dialect="duckdb"))
                            != evidence.after_schema
                        ):
                            raise UnsupportedProbe(
                                "Live inlined output schema differs from the eligible catalog proof"
                            )
                        row = con.execute(sql).fetchone()
                    finally:
                        timer.cancel()
                if (
                    time.monotonic() >= deadline
                    or row is None
                    or len(row) != 1
                    or type(row[0]) is not bool
                ):
                    raise TimeoutError
                different = row[0]
                result.models[name] = ModelValueProbe(
                    "changed" if different else "equal",
                    "Complete current result multisets differ"
                    if different
                    else "Complete current result multisets are equal under the eligible output-type policy",
                    different,
                    True,
                )
            except UnsupportedProbe:
                result.models[name] = ModelValueProbe(
                    "unsupported",
                    "Registered SELECT cannot be safely inlined within the supported SQL boundary",
                )
            except duckdb.OutOfMemoryException:
                result.models[name] = ModelValueProbe(
                    "incomplete",
                    "The exact multiset comparison exceeded the fixed memory/no-spill limit; no equality is inferred",
                )
            except (
                duckdb.Error,
                sqlglot.errors.SqlglotError,
                ValueError,
                RecursionError,
                KeyError,
            ):
                result.models[name] = ModelValueProbe(
                    "incomplete",
                    "The bounded baseline/proposed comparison did not complete; no equality is inferred",
                )
        workspace.validate_snapshot(deadline=deadline)
        if workspace.validate_source(request, deadline=deadline) != source:
            raise UnsupportedProbe("Source schema changed during comparison")
        if time.monotonic() >= deadline:
            raise TimeoutError
        result.supported = True
        result.reason = (
            "Eligible snapshot comparisons completed; inspect every model status and limitations"
        )
    except (TimeoutError, UnsupportedProbe, duckdb.Error, ValueError, KeyError, RecursionError):
        for name in workspace.models:
            result.models[name] = ModelValueProbe(
                "incomplete",
                "Whole-probe provenance or deadline could not be established; no partial equality proof is accepted",
            )
    return result
