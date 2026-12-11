# Implementation status

## Primary product: Data Contract Migration Agent

Local, read-only assessment of proposed source-column rename, type and nullability
changes against registered dbt models. Runtime code is under `src/dcma/`; the
separate `src/dcma/nlq/` analytics experiment is not this product's migration engine.

Delivered:

- Strict request/assessment/action/review contracts, with exact operation arguments,
  complete registered-model coverage, bounded source/metadata access and explicit unknowns.
- Existing compiled dbt manifest/catalog ingestion, model-level lineage and
  conservative SQLGlot column/control tracing; missing compiled/graph edges fail closed.
- Targeted DuckDB static single-value `UNPIVOT` tracing/binding with explicit
  input columns, derived-row dependencies through `DISTINCT`, `GROUP BY ALL`
  and `COUNT(*)`, named-window controls, guarded `LIMIT`/`OFFSET`, and unique
  registered identity resolution for unqualified physical references.
- `DISTINCT ON` keys and simple DuckDB projection `UNNEST` inputs retain
  row-membership dependencies even when a child drops the projected value.
  Unsupported expansion shapes remain unknown. Synthetic NULL witnesses cover
  direct, CTE and registered-parent paths through downstream `COUNT(*)`.
- Isolated schema-only DuckDB counterfactual binding for supported rename/type
  changes: private empty catalogs, strict baseline/output-catalog alignment,
  per-model binding/output-schema facts and no customer-row copy or migration.
- Default verified-lossless signed integer widening policy, requiring completed
  output-schema and read-only current-value comparison; server-side per-project
  `allow_lossless_integer_widening=false` retains strict output-contract review.
- Current-value probe over registered SELECTs using internal bidirectional
  `EXCEPT ALL`, with no customer DDL, source-row copy or raw result-row output.
  Completion/difference facts remain separate from schema-only binding facts.
- Conservative risk policy that distinguishes a changed output contract from a
  parent SQL build failure; only concrete build failures automatically block children.
- Existing bounded NULL samples plus a separate read-only complete current-source
  NULL predicate for NOT NULL proposals, with timeout/error outcomes remaining unknown.
- Source/manifest/catalog/database/citation freshness checks before returning.
- Deterministic review gates: block, review required, or within-scope compatible;
  required engineer checks and an explicit false migration-execution authorization flag.
  A strict source-constraint status blocks existing NULL violations even when
  downstream findings are all independently compatible; incomplete checks require review.
- Zero-model rules, staged and adaptive guarded LLM workflows. Optional migration
  explanations now support native local Ollama/Qwen; hosted access remains explicit CLI-only.
- Bounded local context/output/request/total budgets, invalid-action repair, model
  identity checks and preserved known/unknown usage on failed investigations.
- Lineage-first cited evidence compaction retaining every required model and its
  finding, path, uncertainty and separate typed `schema_check`/`value_check` facts
  when available, with no customer result rows in the model context. It
  fails if required evidence cannot fit; no vector-retrieval accuracy gain is claimed.
- Optional official-SDK stdio migration MCP tools, with source counts, NOT NULL
  predicates and implicit registered current-value reads separately operator-opt-in;
  no arbitrary SQL, shell, connection-string, model-generation or migration tools.
- Migration-first loopback API/UI with strict per-run consent, all risk counts,
  paths, source citations, a separate source-constraint gate, required checks,
  scope, fingerprints, trace and history/export with structured recorded checks.
- A model-free migration evaluator and guarded-model comparison runner with explicit
  inference opt-in, current runtime/source provenance and create-only result files.
- Shared, fingerprinted policy descriptions in CLI, web and MCP assessment
  exports. Metadata-only navigation avoids database hashing and cannot produce
  an assessment. Runtime hashing, probes and source queries share one deadline.
- Apache Iceberg source checks from table metadata JSON or a PyIceberg catalog:
  field-ID renames, v1/v2 type promotions, nullability and identifier-field rules,
  partition/sort source review, catalog-type consistency, and a combined verdict with
  the dbt review. Hive Metastore export readiness: file format, ACID, unsupported and
  promoted types, bucketing, and downstream type-change requests. Metadata only.
- Live PostgreSQL 17 integration checks for metadata, bounded samples, full NULL
  predicates, refused writes, cancellation and end-to-end source review gates,
  with a dedicated PostgreSQL service in CI.

The full evaluation fixture is DuckDB. Live PostgreSQL integration covers the
read-only adapter and source review gates; stable transactional snapshot semantics
and PostgreSQL schema/value counterfactual verification remain unverified.
The schema probe binds/describes registered SQL over empty private relations;
it does not run customer model queries, copy customer rows, prove conversion/value
semantics or apply DDL to a customer database. Supported generator exceptions are
narrow bounded literal integer series and source-independent literal integer/date
spines. General recursive SQL, arbitrary functions and external relations remain
unsupported, as do ordinary `PIVOT` and dynamic/multi-value `UNPIVOT`. Unsupported
or ambiguous forms remain unknown; the additional syntax coverage does not
establish business/value semantics. The NULL predicate does read the current
source through a fixed, bounded-time read-only query and returns no rows; this
is separate from both the schema probe and the still-bounded profile sample.
Model explanations do not independently determine classifications: they must agree
with conservative mechanical labels. No new live Qwen migration-quality result
is implied by offline adapter, scripted-provider, API or MCP tests.

## Evidence and changed policy

[The refocus report](../reports/migration-refocus.md) records current verification.
Results must be tied to the measured frozen source; no final score is implied by
this implementation list. Use the report's verified results and suite/denominator,
not an earlier run's accuracy.
Old migration suites/reports and all analytics outcomes remain preserved. The
12-case pilot and 320-case expansion contain project-authored migration requests
and labels over original Spider2 SQL/data, not official Spider tasks.

Verified lossless signed integer widening can now be compatible by default only
after completed output-schema and current-value checks. Projects can opt out for
strict output-contract review. This does not cover all widening, decimals, future
data or fixed external type contracts. Snapshot-compatible references remain
unchanged; record the policy, unknowns and false-safe findings with every
measurement rather than treating a policy change as proven accuracy improvement.

For supported rename/type cases, baseline-aligned schema binding can establish a
concrete binding failure or output-name/type change instead of relying on a
column-usage heuristic alone. A successful bind is not a general compatibility
proof. Run exports retain schema/value-probe facts, current-source NULL check
completion and the selected compatibility policy alongside the typed
assessment/review, rather than turning an unperformed check into a success claim.

The catalog's historical build lock is preserved separately from today's uv.lock.
The runner verifies the exact frozen recipe identity against existing cases,
prepared bytes and catalog metadata, then records the actual current evaluation
runtime independently. It does not claim to execute the historical environment.

## Not delivered

Automatic migrations or dbt patches, arbitrary browser connection strings/uploads,
remote multi-tenancy, all-dialect column lineage, non-dbt consumer discovery,
formal semantic validation of explanations, production-wide safety, external blind
evaluation and measured migration-LLM quality are not complete.

## Auxiliary BIRD analytics experiment

CLI/API/UI, local Qwen, metadata BM25/optional hybrid embeddings and analytics MCP
remain intact under `src/dcma/nlq/`, with separate `bird-agent` entry points.
Its [frozen V3 report](../reports/bird-v3-measurement.md) contains SQL result-match
measurements only. BIRD EX is not migration-risk accuracy. No additional BIRD
model experiments were run for the refocus.

## Verification

```sh
uv sync --locked --extra mcp
uv run --extra mcp pytest -q
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
node --check src/dcma/web/app.js
node --check src/dcma/nlq/web/app.js
uv build --wheel
```

Software checks, rules predictions and live LLM results are distinct evidence.
Consult the [architecture](migration-workflow.md), [specification](v1-spec.md) and
[evaluation policy](evaluation-plan.md) before reusing a metric or capability claim.
