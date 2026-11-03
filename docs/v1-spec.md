# Version one specification

The Data Contract Migration Agent inspects an existing source column and assesses how a proposed contract change affects downstream datasets. Its users are data engineers reviewing changes before modifying source schemas.

## Supported inputs

A request identifies the environment, source schema, table, column, and exactly one proposed operation:

- Rename to a new column name.
- Change to a proposed database type.
- Allow or prohibit null values.

`src/dcma/contracts.py` defines the typed public interfaces. Generated JSON Schema files are in `schemas/`. Project IDs now support server-registered customer environments; unknown projects are rejected by the runtime registry. Phase 2's evaluator implements VARCHAR and BIGINT type mutations; additional database types require their own execution cases before claims of coverage.

The validated execution environment is DuckDB using the pinned Spider projects. A PostgreSQL read-only adapter is implemented but awaits live integration verification. Compatibility findings are specific to the database engine, inspected SQL, and available metadata. See `docs/implementation-status.md` for delivered and incomplete work.

## Evidence supplied to an investigation

The agent receives a proposed change and allowlisted tools for a registered source database, selected dbt SQL, manifest and catalog. Public evaluation inputs include the starting constraint precondition for cases that relax NOT NULL; the evaluation host prepares that constraint in a disposable copy before granting read-only access.

Metadata identifies which project and snapshot it describes. A source's current database type and declared nullability must be inspected rather than guessed from prose. dbt's resource dependency map provides model-level lineage; column usage must also be checked in SQL expressions, aliases, joins, filters, aggregates, and intermediate CTEs.

## Investigation workflow

1. Validate the request and confirm the source column exists.
2. Verify that database and dbt metadata refer to the intended environment.
3. Find the selected downstream subgraph.
4. Inspect how the proposed column is used, including indirect dependencies.
5. Assess database compatibility and relevant data assumptions.
6. Return structured findings with SQL citations and dependency paths.

The workflow gathers required evidence before model assessment; the adaptive baseline chooses its inspection actions. The application enforces complete scope, citation authenticity, dependency paths, read-only capabilities, bounded validation repair and operation budgets. Budget checks between calls are not a hard billing cap. These additions do not change Phase 2's independent oracle.

## Assessment output

An assessment includes the original request, manifest and baseline database hashes, one finding per inspected model, coverage limitations, and a concise conclusion. A finding contains a model name, classification, explanation, dependency path using dbt unique IDs, and file/line/quote evidence.

| Classification | Meaning |
| --- | --- |
| `confirmed_breaking` | A concrete reference, operation, or contract fails under the proposed change in the supported environment. Downstream models blocked by that failure are identified as indirect impacts. |
| `potentially_breaking` | A plausible value allowed by the changed contract can alter behavior, but the proposal does not necessarily break current data or a declared invariant. |
| `compatible` | No breaking use is found within the inspected scope and assumptions. This is not a guarantee for unknown consumers or arbitrary future data. |
| `unknown` | Essential evidence is unavailable or insufficient for a supported conclusion. |

For the pilot, every selected model appears in the report, including compatible and independent models. This prevents an empty findings list from appearing successful. Impacted models require a source-to-model dependency path; a model independent of the source may have an empty path. Model names use the exact manifest names, such as `SUPPLIER_RETURNS`.

## Nullability semantics

Allowing nulls is a schema change. It does not itself modify current rows. The evaluation therefore executes the DDL alone and then, in separate challenge checks, introduces permitted nulls into copies of actual benchmark rows. An agent should explain the distinction between present-data behavior and future permitted values.

Tightening nullability succeeds on the pilot's non-null snapshots. That result does not establish that future upstream ingestion will satisfy the stronger contract. The null-relaxation scenarios start with an explicitly established NOT NULL precondition because the original benchmark tables are already nullable.

## Scope boundaries

The pilot covers the declared dbt subgraphs, not every dataset in the company. Undeclared BI queries, Python jobs, external services, unselected dbt models, and production source-system changes are outside its evidence coverage.

The current release does not generate migrations, modify customer databases, or deploy changes. The evaluation host alone changes disposable local database copies. A local web interface and server-configured connections are implemented; remote hosting and browser-managed connection setup are outside this release.

## Acceptance criteria

Phase 1 is complete when inputs, outputs, classifications, scope, and assumptions are specified and machine-validated. Phase 2 is complete when both selected subgraphs build from original benchmark source rows, metadata is generated, expected case outcomes are checked through execution, and deliberately incorrect assessments fail the scorer.

## Delivered review and agent boundaries

The public assessment remains schema version 1. Strict Pydantic request and assessment contracts reject extra fields and invalid operation combinations. Model actions have a separate strict, bounded contract: action-specific arguments, complete model findings, and source-line citation IDs are revalidated even when supplied as an already constructed object. These structural checks do not establish business correctness.

`dcma.review.build_review` adds a deterministic typed summary without changing assessment or benchmark labels. Confirmed breaking findings produce `block`; potential impacts, unknown findings or incomplete scope require `review_required`. A nonempty all-compatible scope can produce only `within_scope_compatible`, and a NOT NULL proposal additionally requires a satisfied current-source constraint check. Its strict, separate source status is `not_applicable`, `not_checked`, `satisfied`, `violated` or `incomplete`: a violation blocks even independent compatible findings; absent/incomplete evidence requires review without inventing affected models. Every review retains limitations and deployment checks, identifies affected and unresolved models, and explicitly sets `migration_execution_authorized=false`. It is not an independent critic model, execution oracle, production approval or migration executor.

The default project policy permits verified lossless signed integer widening for the current snapshot only when output-schema and read-only current-value checks complete. The server-side project option `allow_lossless_integer_widening=false` retains strict output-contract review. Preserving source values alone does not establish downstream output-type, decimal or external fixed-contract compatibility; missing/incomplete evidence and unsupported conversions remain unknown. Concrete parent binding/build failures block descendants, but a changed parent output contract alone does not imply that every child fails. Potential and unresolved impacts propagate conservatively; missing physical model edges or ambiguous physical identities cannot establish independence. A bounded NULL sample cannot prove a full NOT NULL constraint safe. A separate completed read-only current-source NULL predicate can establish current absence, but not future ingestion safety.

Supported DuckDB rename/type checks use private empty-catalog `DESCRIBE` binding,
with exact baseline output/catalog alignment and no copied customer rows, model
query results or customer migration. Structured run checks preserve binding status,
the separate build-failure flag and before/after output changes. Successful binding
does not establish real-value conversion feasibility or equality. Targeted tracing
includes explicit static single-value `UNPIVOT`, duplicate/cardinality controls and
named-window dependencies; ordinary pivots, dynamic/multi-value unpivoting and
subquery/parameter LIMIT/OFFSET remain unsupported. These narrow checks do not
change the independent execution oracle or expand the frozen benchmark cases.

A separate current-value probe evaluates allowlisted registered SELECTs and their
counterfactual signed-integer expressions read-only against current rows. Internal
bidirectional `EXCEPT ALL` checks return completion/difference facts, not raw result
rows, and do not apply customer DDL or copy source data. This is not the
metadata-only schema probe, future-data proof or permission to migrate. The UI
and exported run distinguish these checks and preserve the registered policy;
the browser cannot change policy or supply arbitrary query text.

The staged workflow can use lineage-first lexical evidence retrieval. It collects required schema, lineage, model SQL, usage and mechanical observations before selecting cited lines. Retrieval never selects the model scope or changes risk labels: all registered models, paths and uncertainties remain represented. Required evidence that exceeds the configured context cap causes failure, not silent scope truncation. Source text is untrusted; source/citation identity, evidence content and snapshot fingerprints are checked. Cached observations are an internal inspected-evidence capability, not a model-supplied or public API input. Authentic quotations do not prove that an explanation follows from them. No dense embeddings or vector database are required by this migration workflow.

Rules are the default and make no model calls. Explicit local-model strategies use native Ollama, a loopback-only daemon, installed-model identity/capability preflight, strict structured decisions, bounded output/context reservations, and no automatic downloads or hidden retries. Unknown token usage or integrity failures prevent acceptance. Final classifications must agree with the deterministic policy; the LLM explains findings and selects evidence rather than independently overriding risk labels. Hosted use remains a separate explicit CLI option, not the web default. The web UI requires model-sharing consent; SQL and metadata may contain sensitive information even though connection credentials and raw rows are not inspection outputs.

The optional `dcma-mcp` stdio server exposes registered-project inspection, source schema, lineage, model reads, column tracing, evidence retrieval and deterministic assessment/review. It accepts no connection strings, arbitrary SQL, shell actions or arbitrary file paths, and makes no model calls. `--allow-source-profile` operator consent covers bounded source counts, complete NOT NULL predicates and implicit registered current-value comparisons from assessment/retrieval. Eligible default-policy widening calls are rejected before a value query without consent; metadata-only tools and strict-policy widening review remain usable. Raw result rows and migration execution are not exposed. Policy and snapshot freshness are checked before returning. MCP is a tool integration, not a substitute for lineage correctness or review.

Returned assessments recheck manifest/catalog integrity, registered source SQL, local database fingerprints and live source schema. PostgreSQL still has only a metadata fingerprint and no validated live integration or database-content snapshot guarantee. Deadlines are checked between bounded operations and after final validation; they are not process-level cancellation or a provider billing guarantee. The local UI/CLI/API, retrieved evidence and MCP must not be described as proof of production-wide safety or complete column lineage. See the [current migration report](../reports/migration-refocus.md) for measured behavior and remaining limits.
