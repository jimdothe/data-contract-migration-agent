# Migration-risk workflow and trust boundaries

## Product task

The primary product assesses a proposed source-column rename, type change or
nullability change against a registered dbt scope. It returns findings for every
registered model, cited SQL, dependency paths, uncertainty and review requirements.
It never patches dbt, executes a migration or authorizes production deployment.
The BIRD text-to-SQL implementation is an auxiliary experiment, not this product's
risk evaluator or model-quality score.

## Evidence before explanation

1. Strict `ChangeRequest` validation requires exactly the parameter for the chosen
   operation. Source names/types must match compiled dbt catalog metadata; live
   source nullability is inspected separately.
2. Model-level dbt lineage and compiled physical references are checked together.
   A missing graph edge cannot silently establish that a model is independent.
3. Every model's SQL and conservative column/control dependencies are inspected.
   Tracing includes consumed projections, joins, filters, grouping and ordering;
   it is not complete cross-dialect column lineage.
4. Deterministic policy classifies supported findings. Unknown SQL, unsupported
   conversions and incomplete checks remain `unknown`. DuckDB rename/type
   investigations add isolated schema-only counterfactual binding. Tightening
   nullability adds a read-only current-source NULL predicate.
5. An optional local model explains mechanisms and selects evidence IDs from
   inspected source. It cannot change the request, model coverage, graph paths,
   snapshot identity or mechanical labels.
6. The application attaches actual source quotations and validates the final
   assessment, then derives a typed deterministic review summary.

## Schema-only counterfactual binding

`schema_probe.py` builds separate baseline/proposed **empty in-memory DuckDB
catalogs** from the registered source/model schemas. It rewrites uniquely
registered physical references into those private catalogs, orders models by
their dependencies and applies `DESCRIBE` to supported compiled SELECTs. It never
opens a customer database connection, copies customer rows, executes model SQL
to produce customer result rows or applies a proposed migration. The private
catalog's synthetic schema DDL is not customer DDL.

The baseline must bind and its output columns must exactly match the catalog in
name, order and canonical supported type before proposed differences are
attributed to a change. Missing/ambiguous catalog relations, stale baseline
outputs, unsupported types or SQL, cycles and budget failures cannot become a
compatible result. Registered live source metadata and final snapshot freshness
are checked separately by the investigation.

Per-model outcomes distinguish `baseline_invalid`, `unsupported`,
`binding_failure`, `schema_changed`, `schema_unchanged` and `blocked`. The separate
`build_failed` flag controls parent-build blocking. For example, a parent can
still bind but expose a renamed output; a child that ignores that output may
remain unchanged. The probe installs each successful parent's described output
in the private catalog before describing its children. It does not equate an
output-contract impact with failure of the parent's SQL or every descendant.

The SQL/function/type allowlists reject commands, nested DML, unregistered/file
relations, arbitrary UDFs and dynamic table functions. Narrow source-independent
generators are exceptions: structurally checked, bounded literal integer
`generate_series`, and narrowly recognized literal integer/date-spine recursive
CTEs with checked anchors, steps and termination. This is **not** general recursive
query support; arbitrary recursive casts, source-driven recursion and unsupported
generator shapes remain unknown.

Each private connection disables external access and extension loading, uses one
thread, a memory limit and no temporary disk allowance. Timers and between-action
checks bound the probe; parsing is not an OS-isolated hostile-code sandbox.
Successful description establishes binding/output shape only—not row equality,
conversion success for real values, NULL behavior or migration safety. A numeric
operation heuristic cannot override a successful bind to claim a binder failure.

`rules` performs no model calls. The staged `workflow` collects mandatory evidence
first; `react` lets the model choose the same allowlisted actions but still requires
all mandatory inspections before finishing. A valid JSON response or authentic
quote does not establish semantic correctness of an explanation.

## Column and row-dependency coverage

Tracing does not treat an unprojected column as automatically irrelevant. A
derived `COUNT(*)` or constant projection can still depend on upstream filters,
joins, duplicate elimination or grouping. `DISTINCT` and `GROUP BY ALL` retain
dependencies from the projections that determine result cardinality, even if a
child drops one of those outputs. Named-window definitions contribute their
partition/order controls. Literal `LIMIT`/`OFFSET` are inspected; subquery or
parameter forms return unknown rather than concealing another dependency.

The validated DuckDB `UNPIVOT` subset has one value output, one name output and an
explicit static list of input columns. Inputs must resolve against exactly one
registered physical or qualified SELECT/CTE schema. Tracing retains input value
and row-membership dependencies, including NULL-handling uncertainty; schema-only
binding still does not execute or certify those row semantics. Ordinary `PIVOT`,
dynamic column lists and multi-value `UNPIVOT` remain unsupported.

Unqualified physical references are accepted only when the registered identity
is unique. A schema/name collision cannot be resolved by guessing a default
database, treating it as an external relation or declaring independence. These
extensions are targeted generic SQL coverage, not complete SQL/dialect support.

## Conservative risk policy

Confirmed breaking findings block the review. Potential impacts and unresolved
evidence require engineer review. A `within_scope_compatible` verdict is explicitly
limited to the inspected scope and does not permit migration execution.

The default registered project policy permits verified lossless signed integer
widening for the **current snapshot**, not arbitrary type changes. Completed
output-schema checks and read-only current-value comparison must establish the
supported widening; preserving the source values alone is insufficient. Decimal,
narrowing or other conversions, incomplete checks, future data and fixed external
type contracts are not automatically accepted. Set the per-project JSON field
`allow_lossless_integer_widening=false` for strict output-contract review. The
policy is server-side, exposed with the project and preserved with each CLI,
web and MCP assessment. The shared versioned description includes a SHA256
fingerprint of its configuration; it is not a fingerprint of successful checks.
An unchanged canonical type can still be compatible within the inspected scope.

## Read-only current-value comparison

`value_probe.py` is separate from the empty-catalog schema probe. It evaluates
allowlisted registered SELECTs and their counterfactual signed-integer expressions
over actual current rows in a read-only connection, then checks bidirectional
`EXCEPT ALL` inside the database. This preserves duplicate/NULL-sensitive result
comparison without applying customer DDL, copying source rows or returning raw
result rows. Only completion/difference facts and sanitized reasons leave the
probe; the model does not receive witness rows.

Per-model statuses distinguish `equal`, `changed`, `incomplete`, `unsupported`,
`baseline_invalid` and `independent`, with separate `completed` and
`difference_exists` fields. Missing, interrupted or inconsistent evidence must
not be interpreted as equality. An independent model is not a claim that an
unperformed value comparison succeeded. Equal current query results are only
one scoped compatibility condition: they do not prove future behavior, external
fixed-type acceptance or authorize migration. The strict per-project opt-out
remains available for customers whose output-type contract cannot change.

Potential or unresolved parent impacts propagate conservatively. A concrete
parent binding/build failure blocks children, whereas an output-contract change
alone does not automatically mark children as failed. Non-dbt consumers,
ingestion constraints and production behavior outside the registered graph remain
explicit limitations.

## Current-source NOT NULL evidence and review gate

`Database.profile` remains an unordered bounded count sample, never raw rows.
For a proposed NOT NULL constraint, `check_not_null` additionally validates and
quotes the registered identifiers, then runs the fixed read-only predicate
`SELECT EXISTS(SELECT 1 FROM relation WHERE column IS NULL LIMIT 1)`. It does not
accept caller SQL. A found NULL can short-circuit; completed absence establishes
the predicate over all current rows. The reported `complete` flag means the
predicate finished, not that a NULL found by short-circuit counted every row.
The count is only a lower bound (zero or one), not the total NULL count.

Metadata lookup and the predicate each use the existing read-only connection's
timeout/resource safeguards. Interrupted, failed or malformed responses retain
`complete=false` and unknown outcomes with sanitized diagnostics. A clean sample
cannot substitute for a complete predicate. The outer investigation still checks
remaining budgets and final snapshot/schema freshness. Current absence never
proves future ingestion or external-consumer compatibility.

`build_review` strictly checks the adapter evidence and exposes the separate
`source_constraint_status`: `not_applicable`, `not_checked`, `satisfied`,
`violated` or `incomplete`. An existing source NULL blocks tightening even when
all registered models are independent and have compatible findings. Missing or
incomplete evidence requires review. This gate does not invent downstream impact
findings or change model counts; it describes source-constraint feasibility.

## Lineage-first evidence retrieval

`evidence_context.py` compacts already inspected observations into typed context.
It retains **every** registered model, its mechanical finding, dependency path,
usage/uncertainty and at least one authentic citation. It selects additional SQL
lines lexically using the proposed table/column, rather than using similarity to
decide which consumers exist. Source hashes bind exact citation positions,
including leading whitespace. Source/schema/trace identity is checked against
the trusted observation cache and loaded dbt artifacts.

The context carries manifest, catalog, database, per-model source and context
fingerprints. It is UTF-8 bounded. Required evidence that cannot fit causes explicit
failure; models, unknowns and policies are never dropped to meet a budget. Quoted
SQL remains untrusted data, and omitted source lines may matter to interpretation.
Each model can also carry typed `schema_check` facts: probe status, reason,
`build_failed` and before/after output-column changes. These trusted check facts
remain separate from the model's explanation and are not replacement risk labels.
Separate typed `value_check` facts carry current-value status, completion and
difference Booleans plus sanitized reasons when the value probe ran. No raw
customer result or difference-witness rows enter the compact model context.
`--evidence-mode full` retains full tool observations for an explicit comparison.
No embedding model, vector database, benchmark label or prior-answer corpus exists
in this migration retrieval path. The analytics BM25/hybrid retriever is separate.

## Local model and budgets

The default optional migration model is an already installed local `qwen3:8b` via
a trusted loopback Ollama service. The native adapter uses the migration Decision
schema, verifies local model identity/capabilities and reports usage. There is no
model download, remote fallback or hidden retry. A loopback address cannot prove
that a custom service does not forward data; use a trusted local service.

The local profile allocates 16,384 context tokens, thinking off and at most 2,400
output tokens/request. The application reserves decoded prompt bytes conservatively
with template headroom and uses measured-prefix accounting only while the prefix
is unchanged. It never silently truncates inspected evidence. These defaults have
offline protocol coverage, not new live-model quality evidence.

Per-request deadlines, remaining investigation time/tokens, maximum turns/tool
calls, output limits and bounded repairs are enforced separately. Incomplete,
identity-mismatched, over-budget or unaccounted responses fail closed. Known usage
and unknown-call counts survive failed jobs. Unknown cost is not recorded as zero.
Checks occur after final policy and freshness work, not only after generation.
Runtime setup, chunked fingerprinting, source queries and schema/value probes
share one absolute monotonic deadline. A shorter existing deadline is never
extended by the agent, and model request timeouts use the remaining budget after
token estimation and request preparation. Metadata navigation skips database
fingerprinting; a metadata-only workspace cannot produce an assessment.
Adapter timeouts and between-actions guards do not constitute OS-level process
isolation or a hard billing guarantee for arbitrary custom providers.

The CLI supports explicit hosted access separately; the migration web UI accepts
local Ollama only and requires per-run consent before transmitting SQL/metadata.
The UI can run rules when a model is absent or misconfigured. Model configuration
is displayed without probing or loading the service.

## Final review and freshness

Final validation rechecks manifest/catalog bytes, exact inspected source files,
local DuckDB database bytes and live source schema/nullability. Scope, citations,
request identity and dependency paths must match the investigation. The review
object aggregates findings and supplies required engineer checks; it is not an
independent reviewer LLM or execution oracle.

Run results and JSON exports preserve `assessment`, `review`, `checks`, `trace`
and `metrics`. `checks.schema_probe` records structured per-model outcomes and
snapshot/request fingerprints; `checks.not_null_check` records the source
predicate's completion and current constraint result; `checks.value_probe`
records current-value comparison facts separately from metadata-only binding.
The selected compatibility policy is preserved with the run. The review validates the
source predicate's strict Boolean/consistent outcome fields before accepting
`satisfied` or `violated`. Absent checks remain absent—not implicitly successful.
The UI labels this source gate separately from model classification counts and
shows historical records without a source check as not checked.

PostgreSQL fingerprints are metadata-only. Live PostgreSQL 17 integration checks
cover read-only access, source metadata/NULL predicates, cancellation and review
gates. Repeated schema checks do not establish a transactionally consistent
database snapshot. Do not infer production-wide compatibility from local checks.

## MCP boundary

`dcma-mcp` is an optional official-SDK stdio boundary for external hosts. It exposes
registered project listing, source schema, lineage, model SQL, column tracing,
bounded evidence and deterministic `assess_change`. Source profiling, the
current-source NOT NULL predicate and implicit registered current-value comparisons
require `--allow-source-profile`; assessments/retrieval that may perform those
checks are rejected before row queries without that opt-in. Metadata-only tools
remain available, as does strict-policy widening review with no value query.
The schema-only probe uses no customer rows. Tools return no raw rows and cannot accept
connections, arbitrary files, raw SQL, shell actions or model-generation requests.

The CLI/UI uses the same components directly; MCP is not the internal transport
or an accuracy algorithm. SDK in-memory and actual stdio tests exercise discovery,
typed arguments, profiling consent and deterministic assessment without inference.

## Evaluation

Use the original migration suites separately from BIRD. Their original SQL/data
come from Spider2-DBT, but the 12 pilot and 320 expanded migration requests/labels
are project-authored. Preserve their frozen provenance and label boundaries.
Measure task success, classification/impact precision/recall, false-safe findings,
unknowns, evidence integrity, latency and usage. Labels and independent execution
outcomes stay evaluator-side; disposable mutation/rebuilds are never runtime tools.

New source changes require new results; old scores remain historical. The
[refocus report](../reports/migration-refocus.md) separates offline software/rules
verification from live model accuracy, and records preserved artifact hashes.
