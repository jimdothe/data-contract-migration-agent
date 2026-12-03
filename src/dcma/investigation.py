"""Read-only tools and a transparent deterministic baseline, independent of labels."""

from __future__ import annotations

import json
from dataclasses import asdict
from hashlib import sha256

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import build_scope

from dcma.analysis import ColumnAnalyzer
from dcma.contracts import Assessment, ChangeRequest, Coverage, Finding
from dcma.deadlines import deadline_options
from dcma.schema_probe import normalize_static_unpivot_root, safe_literal_series_table
from dcma.workspace import Workspace

LIMITATIONS = [
    "Only registered dbt models are covered; external consumers are not inspected.",
    "Static analysis is conservative; unsupported SQL and conversions return unknown.",
    "Compatibility is scoped to inspected SQL and assumptions, not arbitrary future data.",
    "SQL citations and paths are validated for authenticity, not semantic entailment.",
]


def canonical_type(value: str, dialect: str) -> str:
    return exp.DataType.build(value, dialect=dialect).sql()


class Investigation:
    def __init__(self, workspace: Workspace, request: ChangeRequest):
        self.workspace = workspace
        if workspace.metadata_only:
            raise ValueError("Metadata-only workspace cannot be used for an investigation")
        self.request = request
        self.source = workspace.validate_source(request)
        self.paths = workspace.paths(request)
        self.analyzer = ColumnAnalyzer(workspace, request)
        self.usage = {}
        # Bind exact citation positions in compact context to trusted tool reads,
        # including boundary whitespace that dbt raw_code normalizes away.
        self.inspected_source_hashes = {}
        self.profile_result = None
        self.schema_probe_result = None
        self.value_probe_result = None
        self.read_environment_result = None
        self.allow_lossless_integer_widening = getattr(
            workspace.project, "allow_lossless_integer_widening", True
        )
        self.validate_policy()
        self.build_failure_models = set()
        self.graph_uncertainty = set()
        relations = {
            (
                (node.get("database") or "").lower(),
                node["schema"].lower(),
                node.get("identifier", node.get("alias", node["name"])).lower(),
            ): uid
            for uid, node in {**workspace.sources, **workspace.nodes}.items()
        }
        for model in workspace.models:
            workspace.check_deadline()
            uid = workspace.models[model]
            declared = set(workspace.nodes[uid].get("depends_on", {}).get("nodes", []))
            try:
                tree = sqlglot.parse_one(
                    workspace.read_model(model)["compiled_sql"], read=workspace.project.dialect
                )
                if tree is not None:
                    tree = normalize_static_unpivot_root(tree)
                scope = build_scope(tree)
                if scope is None:
                    self.graph_uncertainty.add(model)
                    continue
                if any(isinstance(function, exp.Anonymous) for function in tree.find_all(exp.Func)):
                    self.graph_uncertainty.add(model)
                for sub_scope in scope.traverse():
                    for _node, source in sub_scope.selected_sources.values():
                        if not isinstance(source, exp.Table):
                            continue
                        if not isinstance(source.this, exp.Identifier):
                            if safe_literal_series_table(source):
                                continue
                            self.graph_uncertainty.add(model)
                            continue
                        if not self.paths[model] and (
                            source.name.lower() == request.table.lower()
                            and (not source.db or source.db.lower() == request.schema_name.lower())
                        ):
                            self.graph_uncertainty.add(model)
                        # A compiled reference to another registered physical
                        # model must be represented in both dbt graph views.
                        # Otherwise an omitted edge could turn a descendant
                        # into an apparently independent, false-safe model.
                        candidates = {
                            relation_uid
                            for (database, schema, name), relation_uid in relations.items()
                            if name == source.name.lower()
                            and (not source.db or schema == source.db.lower())
                            and (not source.catalog or database == source.catalog.lower())
                        }
                        if len(candidates) != 1:
                            self.graph_uncertainty.add(model)
                        elif len(candidates) == 1:
                            parent = next(iter(candidates))
                            if parent not in declared or uid not in workspace.manifest.get(
                                "child_map", {}
                            ).get(parent, []):
                                self.graph_uncertainty.add(model)
            except (sqlglot.errors.SqlglotError, ValueError):
                self.graph_uncertainty.add(model)

    def bind_deadline(self, deadline: float) -> None:
        self.workspace.bind_deadline(deadline)

    def inspect_schema(self) -> dict:
        self.workspace.check_deadline()
        return self.source

    def lineage(self) -> dict:
        self.workspace.check_deadline()
        return {"paths": self.paths, "models": list(self.workspace.models)}

    def read_model(self, model: str) -> dict:
        if model not in self.workspace.models:
            raise ValueError("Model is outside registered scope")
        result = self.workspace.read_model(model)
        self.inspected_source_hashes[model] = sha256(result["sql"].encode("utf-8")).hexdigest()
        return result

    def trace_column(self, model: str) -> dict:
        self.workspace.check_deadline()
        if model not in self.workspace.models:
            raise ValueError("Model is outside registered scope")
        if model not in self.usage:
            self.usage[model] = self.analyzer.inspect(model)
        return asdict(self.usage[model])

    def profile_source(self) -> dict:
        self.workspace.check_deadline()
        if self.profile_result is None:
            # Only publish the cache after every required check completes.
            result = self.workspace.project.database.profile(
                self.request.schema_name,
                self.request.table,
                self.request.column,
                **deadline_options(self.workspace.deadline),
            )
            if self.request.kind == "nullability" and not self.request.nullable:
                result["not_null_check"] = self.workspace.project.database.check_not_null(
                    self.request.schema_name,
                    self.request.table,
                    self.request.column,
                    **deadline_options(self.workspace.deadline),
                )
            self.workspace.check_deadline()
            self.profile_result = result
        return self.profile_result

    def probe_schema(self):
        """Bind trusted compiled SQL against isolated schemas, never customer rows.

        A successful bind is not a value-equivalence or conversion-safety proof.
        The result is cached only within this snapshot-bound investigation.
        """
        self.workspace.check_deadline()
        if self.schema_probe_result is None:
            from dcma.schema_probe import probe_workspace

            self.schema_probe_result = probe_workspace(self.workspace, self.request)
        return self.schema_probe_result

    def validate_policy(self) -> None:
        policy = getattr(self.workspace.project, "allow_lossless_integer_widening", True)
        if type(policy) is not bool or policy != self.allow_lossless_integer_widening:
            raise ValueError("Project compatibility policy changed during investigation")

    def check_read_environment(self) -> None:
        """Metadata-only closure guard, including apparently independent SQL.

        Stored macros and views can hide source reads from parsed SQL/dbt edges.
        A static unused-column path must not bypass this check. No model/source
        result query is executed here; adapter metadata operations remain bounded.
        """
        self.workspace.check_deadline()
        if self.read_environment_result is not None:
            return
        if self.workspace.project.database.kind != "duckdb":
            return
        self.read_environment_result = {
            "supported": False,
            "method": "duckdb_registered_base_table_and_function_metadata",
            "raw_values_read": False,
            "reason": "Registered SQL closure could not be established from bounded live metadata.",
        }
        try:
            from dcma.schema_probe import UnsupportedProbe, _relations
            from dcma.value_probe import _guard_opaque_objects

            _registered, uids = _relations(self.workspace)
            inputs = {uids[uid] for uid in self.workspace.sources}
            if len({key[0] for key in inputs}) > 1:
                raise UnsupportedProbe("Multiple logical source catalogs are unsupported")
            with self.workspace.project.database.connect(
                **deadline_options(self.workspace.deadline)
            ) as con:
                _guard_opaque_objects(con, inputs)
            self.read_environment_result["supported"] = True
            self.read_environment_result["reason"] = (
                "Registered raw sources are base tables in one logical catalog; no persistent custom function overrides were found. This checks metadata, not current result equality."
            )
        except Exception:  # noqa: BLE001 -- database errors can expose private SQL or paths
            return

    def probe_values(self):
        """Compare registered current-query values without applying a migration."""
        self.workspace.check_deadline()
        if self.value_probe_result is None:
            from dcma.value_probe import probe_widening_values

            self.value_probe_result = probe_widening_values(
                self.workspace, self.request, schema_result=self.probe_schema()
            )
        return self.value_probe_result

    def classify_widening(self, model: str, probe) -> tuple[str, str]:
        self.validate_policy()
        if not self.allow_lossless_integer_widening:
            return (
                "unknown",
                "The project requires strict consumer output types. Integer widening needs explicit consumer-contract review even if source values are preserved.",
            )
        if probe is None or probe.status not in ("schema_unchanged", "schema_changed"):
            return "unknown", "Integer widening lacks a completed original/proposed schema check."
        checked = self.probe_values()
        proof_matches = (
            checked.supported
            and checked.manifest_sha256 == self.workspace.manifest_hash
            and checked.catalog_sha256 == self.workspace.catalog_hash
            and checked.database_sha256 == self.workspace.database_hash
            and checked.request_sha256
            == sha256(json.dumps(self.request.model_dump(), sort_keys=True).encode()).hexdigest()
            and set(checked.models) == set(self.workspace.models)
        )
        result = checked.models.get(model) if proof_matches else None
        if result is not None and result.completed:
            if result.status == "equal" and result.difference_exists is False:
                return (
                    "compatible",
                    "The configured policy accepts lossless signed-integer widening. The isolated schema check found only allowed output types, and a read-only comparison preserved the complete current query-result multiset (including duplicates and NULLs). Future data and external fixed-type contracts remain unverified.",
                )
            if result.status == "changed" and result.difference_exists is True:
                return (
                    "potentially_breaking",
                    "A read-only original/proposed query comparison found changed current output values despite an eligible integer-widening schema. Review the behavioral impact; no business invariant or migration execution is assumed.",
                )
        return (
            "unknown",
            "Integer widening could not complete a supported, snapshot-bound current-value comparison: "
            + (
                result.reason
                if result is not None
                else "The complete proof is unavailable or does not match this request and snapshot."
            ),
        )

    def verification_checks(self) -> dict:
        """Return only checks already performed, with no new database/model calls."""
        return {
            "read_environment": self.read_environment_result,
            "schema_probe": self.schema_probe_result.to_dict()
            if self.schema_probe_result is not None
            else None,
            "value_probe": self.value_probe_result.to_dict()
            if self.value_probe_result is not None
            else None,
            "not_null_check": self.profile_result.get("not_null_check")
            if self.profile_result is not None
            else None,
        }

    def baseline(self) -> Assessment:
        self.workspace.check_deadline()
        self.validate_policy()
        self.check_read_environment()
        self.build_failure_models = set()
        if (
            self.request.kind == "nullability"
            and not self.request.nullable
            and (self.read_environment_result is None or self.read_environment_result["supported"])
        ):
            # Feasibility of a source constraint is a separate review gate even
            # when the registered downstream scope is independent of the source.
            self.profile_source()
        findings = []
        for model in self.workspace.models:
            usage = self.trace_column(model)
            label, reason = self.classify(model, usage)
            findings.append(
                Finding(
                    model=model,
                    classification=label,
                    reason=reason,
                    dependency_path=self.paths[model],
                    evidence=[self.workspace.evidence(model, self.request.column)],
                )
            )
        # A binding/build failure blocks descendants. An output-contract change
        # does not: a child can ignore that changed field and still build unchanged.
        changed = True
        while changed:
            changed = False
            broken = {
                self.workspace.models[f.model]
                for f in findings
                if f.model in self.build_failure_models
            }
            for finding in findings:
                parents = self.workspace.nodes[self.workspace.models[finding.model]]["depends_on"][
                    "nodes"
                ]
                if broken.intersection(parents) and finding.classification != "confirmed_breaking":
                    finding.classification = "confirmed_breaking"
                    finding.reason = "A required parent model is predicted to fail; this model is indirectly blocked."
                    self.build_failure_models.add(finding.model)
                    changed = True
                elif finding.classification in ("compatible", "potentially_breaking") and any(
                    f.classification == "unknown" and self.workspace.models[f.model] in parents
                    for f in findings
                ):
                    finding.classification = "unknown"
                    finding.reason = "A required parent has unresolved analysis or lineage; compatibility cannot be established."
                    changed = True
                elif finding.classification == "compatible" and any(
                    f.classification == "potentially_breaking"
                    and self.workspace.models[f.model] in parents
                    for f in findings
                ):
                    finding.classification = "potentially_breaking"
                    finding.reason = "A required parent has a potential behavioral impact; this model cannot be declared independent of that impact."
                    changed = True
        return self.make_assessment(
            findings, "Deterministic static-analysis baseline; no LLM was used."
        )

    def classify(self, model: str, usage: dict) -> tuple[str, str]:
        request = self.request
        environment = getattr(self, "read_environment_result", None)
        if environment is not None and not environment["supported"]:
            return "unknown", environment["reason"]
        if model in self.graph_uncertainty:
            return (
                "unknown",
                "Compiled SQL and dbt lineage do not establish independence; refresh or repair the metadata.",
            )
        if not self.paths[model]:
            return "compatible", "No dependency on this source exists in the selected dbt graph."
        probe = None
        if request.kind in ("rename", "type") and self.workspace.project.dialect == "duckdb":
            checked = self.probe_schema()
            probe = checked.models.get(model) if checked.supported else None
            if probe is not None and probe.build_failed:
                self.build_failure_models.add(model)
                return (
                    "confirmed_breaking",
                    "An isolated schema-only DuckDB check bound the original SQL but the proposed schema cannot bind this model: "
                    + probe.reason,
                )
            if probe is not None and probe.status == "schema_changed":
                before_type = canonical_type(
                    self.source["column"]["type"], self.workspace.project.dialect
                )
                after_type = (
                    canonical_type(request.new_type, self.workspace.project.dialect)
                    if request.kind == "type"
                    else None
                )
                signed_width = {"TINYINT": 1, "SMALLINT": 2, "INT": 4, "BIGINT": 8}
                only_integer_widening = all(
                    change["before"] is not None
                    and change["after"] is not None
                    and change["before"]["name"] == change["after"]["name"]
                    and change["before"]["type"] in signed_width
                    and change["after"]["type"] in signed_width
                    and signed_width[change["after"]["type"]]
                    > signed_width[change["before"]["type"]]
                    for change in probe.output_changes
                )
                if (
                    before_type in ("TINYINT", "SMALLINT", "INT")
                    and after_type == "BIGINT"
                    and only_integer_widening
                ):
                    if usage["uncertainty"]:
                        return "unknown", "Column analysis is incomplete: " + usage["uncertainty"]
                    return self.classify_widening(model, probe)
                return (
                    "confirmed_breaking",
                    "The isolated schema-only check found a changed output name or type. This is an output-contract impact, not evidence that this model or every child fails to build. "
                    + probe.reason,
                )
        if request.kind == "nullability" and not request.nullable:
            # Applying the source constraint can fail even when this particular
            # downstream model never projects the changed source column.
            profile = self.profile_source()
            constraint = profile.get("not_null_check", {})
            if profile["null_rows"] or (
                constraint.get("complete") and constraint.get("has_null") is True
            ):
                return (
                    "confirmed_breaking",
                    "An existing source NULL violates the proposed NOT NULL constraint; the source change cannot be applied to the current rows.",
                )
            if not profile["complete_scan"] and not (
                constraint.get("complete") and constraint.get("has_null") is False
            ):
                return (
                    "unknown",
                    "The sample found no NULLs but the complete current-source constraint check did not finish. Absence is unproven; retry a complete constraint check.",
                )
            return (
                "compatible",
                "A completed current-source check found no NULLs; downstream SQL is unchanged. Future ingestion and external consumers remain outside this compatibility claim.",
            )
        if usage["uncertainty"]:
            return "unknown", "Column analysis is incomplete: " + usage["uncertainty"]
        if (
            request.kind in ("rename", "type")
            and self.workspace.project.dialect == "duckdb"
            and (probe is None or probe.status in ("unsupported", "baseline_invalid"))
            and (request.kind == "rename" or not usage["used"])
        ):
            return (
                "unknown",
                "The schema-only check could not validate this model's baseline and proposed binding; unused output lineage alone does not prove that all SQL references still bind.",
            )
        if not usage["used"]:
            return (
                "compatible",
                "The source column does not reach consumed projections or relational controls.",
            )
        if request.kind == "rename":
            if probe is not None and probe.status == "schema_unchanged":
                return (
                    "compatible",
                    "The schema-only check bound the proposed rename and preserved this model's output schema; inspected rename semantics preserve values. External consumers and data-dependent behavior remain outside this claim.",
                )
            return (
                "unknown",
                "The source column reaches this model, but rename binding or output-contract effects could not be independently established.",
            )
        if request.kind == "nullability":
            return (
                "potentially_breaking",
                "Permitting NULL can change consumed expressions or row membership; unchanged current rows do not establish future safety.",
            )
        before = canonical_type(self.source["column"]["type"], self.workspace.project.dialect)
        after = canonical_type(request.new_type, self.workspace.project.dialect)
        if before == after:
            return (
                "compatible",
                "The proposed canonical type is unchanged; consumed values and types are preserved.",
            )
        if before in ("TINYINT", "SMALLINT", "INT") and after == "BIGINT":
            return self.classify_widening(model, probe)
        if (
            after in ("TEXT", "VARCHAR")
            and usage["numeric_operation"]
            and self.workspace.project.dialect == "duckdb"
        ):
            if probe is not None and probe.status == "schema_unchanged":
                return (
                    "unknown",
                    "The schema-only check still binds with unchanged output types, so a numeric-operation heuristic cannot establish failure. Data-dependent cast/conversion behavior needs an isolated value check.",
                )
            self.build_failure_models.add(model)
            return (
                "confirmed_breaking",
                "The column feeds numeric arithmetic or numeric COALESCE, incompatible with VARCHAR in the supported DuckDB environment.",
            )
        return (
            "unknown",
            "The conversion and its consumer semantics are outside the validated type rules.",
        )

    def make_assessment(self, findings: list[Finding], conclusion: str) -> Assessment:
        limitations = LIMITATIONS.copy()
        if self.workspace.project.database.kind == "postgres":
            limitations.append(
                "PostgreSQL provenance is a metadata fingerprint, not a database content snapshot."
            )
        return Assessment(
            schema_version=1,
            request=self.request,
            manifest_sha256=self.workspace.manifest_hash,
            baseline_database_sha256=self.workspace.database_hash,
            findings=findings,
            coverage=Coverage(
                scope="selected_dbt_subgraph",
                inspected_models=list(self.workspace.models),
                limitations=limitations,
            ),
            conclusion=conclusion,
        )

    def validate_assessment(self, report: Assessment) -> None:
        self.validate_policy()
        self.workspace.validate_snapshot()
        if self.workspace.validate_source(self.request) != self.source:
            raise ValueError(
                "Source schema changed during investigation; retry against stable metadata"
            )
        if report.request != self.request:
            raise ValueError("Assessment changed the requested operation")
        if (
            report.manifest_sha256 != self.workspace.manifest_hash
            or report.baseline_database_sha256 != self.workspace.database_hash
        ):
            raise ValueError("Assessment snapshot fingerprints do not match")
        if {f.model for f in report.findings} != set(self.workspace.models):
            raise ValueError("Assessment must cover exactly the registered model scope")
        if set(report.coverage.inspected_models) != set(self.workspace.models):
            raise ValueError("Coverage does not match inspected models")
        for finding in report.findings:
            if finding.dependency_path != self.paths[finding.model]:
                raise ValueError("Dependency path does not match the inspected graph")
        self.workspace.check_evidence(report.findings)

    def dispatch(self, name: str, arguments: dict) -> dict:
        operations = {
            "inspect_schema": self.inspect_schema,
            "lineage": self.lineage,
            "read_model": self.read_model,
            "trace_column": self.trace_column,
            "profile_source": self.profile_source,
            "mechanical_assessment": lambda: self.baseline().model_dump(),
        }
        if name not in operations:
            raise ValueError("Tool is not allowlisted")
        return operations[name](**arguments)
