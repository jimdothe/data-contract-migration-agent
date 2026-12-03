"""Conservative column dependency analysis over compiled SQL, not string matching."""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import Scope, build_scope
from sqlglot.schema import MappingSchema

from dcma.contracts import ChangeRequest
from dcma.workspace import Workspace


class UnsupportedSQL(ValueError):
    pass


@dataclass
class Usage:
    used: bool
    numeric_operation: bool = False
    contexts: list[str] = field(default_factory=list)
    uncertainty: str | None = None


class ColumnAnalyzer:
    """Trace only consumed projections, plus filters/join/group/order dependencies.

    This avoids treating an unused column in an intermediate SELECT * as a
    downstream dependency. Unsupported constructs fail closed to unknown.
    """

    def __init__(self, workspace: Workspace, request: ChangeRequest):
        self.workspace = workspace
        self.request = request
        self.scopes: dict[str, Scope] = {}
        self.active = set()
        self.memo = {}
        self.control_memo = {}
        self.control_active = set()
        self.unpivot_info = {}
        self.contexts = set()
        self.numeric = False
        self.paths = workspace.paths(request)
        self.relations = []
        model_names = {uid: name for name, uid in workspace.models.items()}
        for group, nodes in (("sources", workspace.sources), ("nodes", workspace.nodes)):
            for uid, node in nodes.items():
                item = workspace.catalog.get(group, {}).get(uid, {})
                metadata = item.get("metadata", {})
                key = (
                    (metadata.get("database") or node.get("database") or "").lower(),
                    (metadata.get("schema") or node["schema"]).lower(),
                    (
                        metadata.get("name")
                        or node.get("identifier", node.get("alias", node["name"]))
                    ).lower(),
                )
                self.relations.append((key, model_names.get(uid)))

    def scope(self, name: str) -> Scope:
        if name not in self.scopes:
            sql = self.workspace.read_model(name)["compiled_sql"]
            if not sql:
                raise UnsupportedSQL("Missing compiled SQL; compile the dbt project first")
            parsed = sqlglot.parse(sql, read=self.workspace.project.dialect)
            from dcma.schema_probe import normalize_static_unpivot_root, safe_static_unpivot

            if len(parsed) != 1:
                raise UnsupportedSQL("Only one SELECT statement is supported")
            tree = normalize_static_unpivot_root(parsed[0])
            if not isinstance(tree, (exp.Select, exp.Union)):
                raise UnsupportedSQL(
                    "Only SELECT and positional UNION ALL statements with nonrecursive CTEs are supported"
                )
            for operation in tree.find_all(exp.SetOperation):
                if (
                    type(operation) is not exp.Union
                    or operation.args.get("distinct") is not False
                    or any(operation.args.get(key) for key in ("by_name", "side", "kind", "on"))
                    or any(
                        operation.args.get(key) is not None for key in ("order", "limit", "offset")
                    )
                ):
                    raise UnsupportedSQL(
                        "Only positional UNION ALL without union-level controls is supported"
                    )
            if any(
                isinstance(node, (exp.DDL, exp.DML, exp.Command, exp.Into)) for node in tree.walk()
            ):
                raise UnsupportedSQL("Data-changing commands are unsupported")
            for pivot in tree.find_all(exp.Pivot):
                if self.workspace.project.dialect != "duckdb":
                    raise UnsupportedSQL("UNPIVOT requires the validated DuckDB dialect")
                # Before qualification, validate the static shape without
                # assuming that its inputs exist. Actual input membership is
                # checked against the qualified physical/CTE schema below.
                fields = pivot.args.get("fields") or []
                inputs = fields[0].expressions if len(fields) == 1 else []
                names = {
                    item.this.name if isinstance(item, exp.PivotAlias) else item.name
                    for item in inputs
                    if isinstance(item, (exp.Column, exp.PivotAlias))
                }
                if not safe_static_unpivot(pivot, names):
                    raise UnsupportedSQL("Only static single-value UNPIVOT is supported")
                # SQLGlot otherwise treats CTE input names as ambiguous. Bind
                # them only to this exact underlying relation, never a guessed
                # table; qualification still verifies every input below.
                alias = pivot.parent.alias_or_name
                if alias:
                    for item in inputs:
                        column = item.this if isinstance(item, exp.PivotAlias) else item
                        if not column.table:
                            column.set("table", exp.to_identifier(alias, quoted=True))
            if any(join.args.get("method") == "NATURAL" for join in tree.find_all(exp.Join)):
                raise UnsupportedSQL(
                    "NATURAL JOIN implicit-name dependencies require separate analysis"
                )
            if any(cte.args.get("recursive") for cte in tree.find_all(exp.With)):
                raise UnsupportedSQL("Recursive CTEs are unsupported")
            if any(isinstance(node, exp.Anonymous) for node in tree.walk()):
                raise UnsupportedSQL("UDFs require separate analysis")
            qualified = qualify(
                tree,
                dialect=self.workspace.project.dialect,
                schema=self.workspace.schema,
                validate_qualify_columns=True,
            )
            scope = build_scope(qualified)
            if scope is None or any(s.is_correlated_subquery for s in scope.traverse()):
                raise UnsupportedSQL("Correlated subqueries are unsupported")
            for nested in scope.traverse():
                if isinstance(nested.expression, exp.SetOperation):
                    self._union(nested)
                self._unpivot(nested)
            self.scopes[name] = scope
        return self.scopes[name]

    def _physical_relation(self, table: exp.Table):
        candidates = [
            (key, model)
            for key, model in self.relations
            if key[2] == table.name.lower()
            and (not table.db or key[1] == table.db.lower())
            and (not table.catalog or key[0] == table.catalog.lower())
        ]
        if len(candidates) != 1:
            raise UnsupportedSQL("Physical relation is not uniquely registered in the catalog")
        return candidates[0]

    def _registered_model(self, table: exp.Table) -> str | None:
        return self._physical_relation(table)[1]

    def _union(self, scope: Scope):
        """Validate positional UNION ALL shape independently of selected outputs."""
        tree = scope.expression
        if (
            type(tree) is not exp.Union
            or tree.args.get("distinct") is not False
            or any(tree.args.get(key) for key in ("by_name", "side", "kind", "on"))
            or any(tree.args.get(key) is not None for key in ("order", "limit", "offset"))
            or len(scope.union_scopes) != 2
        ):
            raise UnsupportedSQL(
                "Only positional UNION ALL without union-level controls is supported"
            )
        left, right = scope.union_scopes
        if any(
            not isinstance(branch.expression, (exp.Select, exp.Union)) for branch in (left, right)
        ):
            raise UnsupportedSQL("UNION ALL branches require SELECT scopes")
        first, second = left.expression.selects, right.expression.selects
        names = [projection.alias_or_name.lower() for projection in first]
        if (
            not first
            or len(first) != len(second)
            or not all(names)
            or len(names) != len(set(names))
            or any(projection.is_star for projection in (*first, *second))
        ):
            raise UnsupportedSQL(
                "UNION ALL needs equal widths and unique first-branch output names"
            )
        return left, right

    def _unpivot(self, scope: Scope):
        """Map synthetic UNPIVOT outputs to one validated underlying relation."""
        if id(scope) in self.unpivot_info:
            return self.unpivot_info[id(scope)]
        pivots = scope.pivots
        if not pivots:
            self.unpivot_info[id(scope)] = None
            return None
        if len(pivots) != 1:
            raise UnsupportedSQL("Multiple or stacked UNPIVOT operations require separate analysis")
        from dcma.schema_probe import safe_static_unpivot

        pivot = pivots[0]
        if not isinstance(pivot.parent, (exp.Table, exp.Subquery)):
            raise UnsupportedSQL("UNPIVOT has no validated underlying relation")
        alias = pivot.parent.alias_or_name
        relation = scope.sources.get(alias)
        # SQLGlot retains a pivoted CTE reference as a Table in sources even
        # though cte_sources still holds its exact underlying SELECT scope.
        if (
            isinstance(relation, exp.Table)
            and not relation.db
            and not relation.catalog
            and relation.name in scope.cte_sources
        ):
            relation = scope.cte_sources[relation.name]
        if isinstance(relation, Scope):
            if not isinstance(relation.expression, exp.Select):
                raise UnsupportedSQL("UNPIVOT requires a SELECT input scope")
            names = [p.alias_or_name for p in relation.expression.selects]
            if any(not name or p.is_star for name, p in zip(names, relation.expression.selects)):
                raise UnsupportedSQL("UNPIVOT input projections are ambiguous")
        elif isinstance(relation, exp.Table):
            physical, _model = self._physical_relation(relation)
            canonical = relation.copy()
            canonical.set("catalog", exp.to_identifier(physical[0]) if physical[0] else None)
            canonical.set("db", exp.to_identifier(physical[1]))
            names = MappingSchema(
                self.workspace.schema, dialect=self.workspace.project.dialect
            ).column_names(canonical)
        else:
            raise UnsupportedSQL("UNPIVOT input relation cannot be resolved")
        if len(names) != len({name.lower() for name in names}) or not safe_static_unpivot(
            pivot, set(names)
        ):
            raise UnsupportedSQL("UNPIVOT input/output names are not statically validated")
        field = pivot.args["fields"][0]
        inputs = [
            item.this if isinstance(item, exp.PivotAlias) else item for item in field.expressions
        ]
        result = {
            "pivot": pivot,
            "relation": relation,
            "input_alias": alias,
            "output_alias": pivot.alias_or_name or alias,
            "value": pivot.expressions[0].name.lower(),
            "name": field.this.name.lower(),
            "inputs": [column.name for column in inputs],
        }
        self.unpivot_info[id(scope)] = result
        return result

    def _relation_column(self, relation, column):
        if isinstance(relation, Scope):
            return self.resolve(relation, column)
        if isinstance(relation, exp.Table):
            return self.table_column(relation, column)
        raise UnsupportedSQL("Unresolved underlying column relation")

    def _unpivot_inputs(self, info):
        result = set()
        for column in info["inputs"]:
            result |= self._relation_column(info["relation"], column)
        return result

    def table_column(self, table: exp.Table, column: str) -> set[tuple[str, str, str]]:
        physical, name = self._physical_relation(table)
        if name:
            if not self.paths[name]:
                return {(physical[1], physical[2], column.lower())}
            return self.resolve(self.scope(name), column)
        return {(physical[1], physical[2], column.lower())}

    def expression_dependencies(self, scope: Scope, expression: exp.Expression) -> set:
        result = set()
        target = (
            self.request.schema_name.lower(),
            self.request.table.lower(),
            self.request.column.lower(),
        )
        for column in expression.find_all(exp.Column):
            owner = column.find_ancestor(exp.Select)
            if owner is not scope.expression:
                raise UnsupportedSQL("Nested scalar subqueries require separate analysis")
            info = self._unpivot(scope)
            if info and column.table.lower() == info["output_alias"].lower():
                if column.name.lower() == info["value"]:
                    dependencies = self._unpivot_inputs(info)
                elif column.name.lower() == info["name"]:
                    # The name is literal metadata, not a source-row value.
                    # Input metadata/NULL membership is accounted for in the
                    # scope-wide relational dependencies below.
                    dependencies = set()
                else:
                    if column.name.lower() in {name.lower() for name in info["inputs"]}:
                        raise UnsupportedSQL(
                            "UNPIVOT removes its input columns from passthrough output"
                        )
                    dependencies = self._relation_column(info["relation"], column.name)
            elif isinstance(scope.sources.get(column.table), (Scope, exp.Table)):
                dependencies = self._relation_column(scope.sources[column.table], column.name)
            elif not column.table:
                # ORDER BY can retain an unqualified output alias after qualification.
                projections = [
                    p
                    for p in scope.expression.selects
                    if p.alias_or_name.lower() == column.name.lower()
                ]
                if len(projections) != 1 or projections[0] is column:
                    raise UnsupportedSQL("Unresolved output alias")
                dependencies = self.expression_dependencies(scope, projections[0])
            else:
                raise UnsupportedSQL("Unresolved column relation")
            result |= dependencies
            if target in dependencies:
                self.contexts.add(expression.sql(dialect=self.workspace.project.dialect)[:1000])
                # Type checks are intentionally narrow. Other conversions remain unknown.
                ancestor = column.parent
                while ancestor is not None:
                    if ancestor is scope.expression:
                        break
                    if isinstance(ancestor, (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Sum, exp.Avg)):
                        self.numeric = True
                    if isinstance(ancestor, exp.Coalesce) and any(
                        isinstance(item, exp.Literal) and item.is_number for item in ancestor.walk()
                    ):
                        self.numeric = True
                    ancestor = ancestor.parent
        return result

    def relational_dependencies(self, scope: Scope) -> set:
        """Dependencies that affect row membership even for COUNT(*)/constants."""
        key = id(scope)
        if key in self.control_memo:
            return self.control_memo[key]
        if key in self.control_active:
            raise UnsupportedSQL("Cyclic relational dependency")
        self.control_active.add(key)
        try:
            if isinstance(scope.expression, exp.SetOperation):
                result = set()
                for branch in self._union(scope):
                    result |= self.relational_dependencies(branch)
                self.control_memo[key] = result
                return result
            if not isinstance(scope.expression, exp.Select):
                raise UnsupportedSQL("Unsupported relational query scope")
            result = set()
            for name in (
                "where",
                "group",
                "having",
                "qualify",
                "order",
                "limit",
                "offset",
                "distinct",
            ):
                control = scope.expression.args.get(name)
                if control is not None:
                    if name in {"limit", "offset"} and any(
                        isinstance(node, (exp.Select, exp.Subquery, exp.Parameter, exp.Placeholder))
                        for node in control.walk()
                    ):
                        raise UnsupportedSQL(
                            "Subquery or parameter LIMIT/OFFSET requires separate analysis"
                        )
                    result |= self.expression_dependencies(scope, control)
            # DuckDB permits UNNEST in a SELECT expression. It changes the
            # number of rows even when an outer query discards that output.
            # SQLGlot represents projection UNNEST as Explode, whereas FROM
            # UNNEST is an Unnest relation and needs its own binding analysis.
            for projection in scope.expression.selects:
                for expansion in projection.find_all(exp.Explode):
                    if expansion.find_ancestor(exp.Select) is not scope.expression:
                        raise UnsupportedSQL("Nested scalar subqueries require separate analysis")
                    if (
                        self.workspace.project.dialect != "duckdb"
                        or type(expansion) is not exp.Explode
                        or expansion.this is None
                        or expansion.args.get("expressions")
                        or any(expansion.this.find_all(exp.Explode))
                    ):
                        raise UnsupportedSQL(
                            "Only nonrecursive single-input DuckDB projection UNNEST is supported"
                        )
                    result |= self.expression_dependencies(scope, expansion)
            for join in scope.expression.args.get("joins", []):
                if join.args.get("on") is not None:
                    result |= self.expression_dependencies(scope, join.args["on"])
            group = scope.expression.args.get("group")
            if scope.expression.args.get("distinct") is not None or (
                group is not None and group.args.get("all") is True
            ):
                # Even an output dropped by a child can change duplicate
                # elimination and therefore the child's result cardinality.
                for projection in scope.expression.selects:
                    result |= self.expression_dependencies(scope, projection)
            for window in scope.expression.args.get("windows") or []:
                result |= self.expression_dependencies(scope, window)
            info = self._unpivot(scope)
            if info:
                result |= self._unpivot_inputs(info)
                target = (
                    self.request.schema_name.lower(),
                    self.request.table.lower(),
                    self.request.column.lower(),
                )
                if target in result:
                    self.contexts.add(
                        info["pivot"].sql(dialect=self.workspace.project.dialect)[:1000]
                    )
                # INCLUDE NULLS is conservatively included too: this module
                # does not certify metadata/name or value behavior as safe.
            for _node, relation in scope.selected_sources.values():
                if isinstance(relation, Scope):
                    result |= self.relational_dependencies(relation)
                elif isinstance(relation, exp.Table):
                    if (
                        not relation.db
                        and not relation.catalog
                        and relation.name in scope.cte_sources
                    ):
                        result |= self.relational_dependencies(scope.cte_sources[relation.name])
                        continue
                    model = self._registered_model(relation)
                    if model and self.paths[model]:
                        result |= self.relational_dependencies(self.scope(model))
                else:
                    raise UnsupportedSQL(
                        "Table-valued or lateral sources require separate dependency analysis"
                    )
            self.control_memo[key] = result
            return result
        finally:
            self.control_active.remove(key)

    def resolve(self, scope: Scope, output: str) -> set:
        if isinstance(scope.expression, exp.SetOperation):
            self._union(scope)
        selected = [
            index
            for index, projection in enumerate(scope.expression.selects)
            if projection.alias_or_name.lower() == output.lower()
        ]
        if len(selected) != 1:
            raise UnsupportedSQL("Ambiguous or unexpanded output projection")
        return self._resolve_position(scope, selected[0])

    def _resolve_position(self, scope: Scope, position: int) -> set:
        # Later UNION branches may have different or repeated aliases. UNION
        # output identity is established only by the first branch's position.
        key = (id(scope), position)
        if key in self.memo:
            return self.memo[key]
        if key in self.active:
            raise UnsupportedSQL("Cyclic column dependency")
        self.active.add(key)
        try:
            if isinstance(scope.expression, exp.SetOperation):
                result = set()
                for branch in self._union(scope):
                    result |= self._resolve_position(branch, position)
                result |= self.relational_dependencies(scope)
                self.memo[key] = result
                return result
            if not isinstance(scope.expression, exp.Select):
                raise UnsupportedSQL("Unsupported query scope")
            projections = scope.expression.selects
            if position >= len(projections) or projections[position].is_star:
                raise UnsupportedSQL("Ambiguous or unexpanded output projection")
            result = self.expression_dependencies(scope, projections[position])
            result |= self.relational_dependencies(scope)
            self.memo[key] = result
            return result
        finally:
            self.active.remove(key)

    def inspect(self, name: str) -> Usage:
        self.contexts = set()
        self.numeric = False
        # Memoization is per model inspection so context/type evidence is not lost.
        self.memo = {}
        self.control_memo = {}
        self.control_active = set()
        try:
            scope = self.scope(name)
            dependencies = set()
            for projection in scope.expression.selects:
                dependencies |= self.resolve(scope, projection.alias_or_name)
            target = (
                self.request.schema_name.lower(),
                self.request.table.lower(),
                self.request.column.lower(),
            )
            return Usage(target in dependencies, self.numeric, sorted(self.contexts))
        except (sqlglot.errors.SqlglotError, ValueError, RecursionError, KeyError) as exc:
            return Usage(False, uncertainty=str(exc))
