# Version one specification

The Data Contract Migration Agent will inspect an existing source column and predict how a proposed contract change affects downstream datasets. Its users are data engineers reviewing changes before modifying source schemas.

## Supported inputs

A request identifies the environment, source schema, table, column, and exactly one proposed operation:

- Rename to a new column name.
- Change to a proposed database type.
- Allow or prohibit null values.

`src/dcma/contracts.py` defines the typed public interfaces. Generated JSON Schema files are in `schemas/`. Phase 2's evaluator implements VARCHAR and BIGINT type mutations; additional database types require their own execution cases before claims of coverage.

The initial execution environment is DuckDB using the pinned Spider projects. PostgreSQL and other database connections will be added through adapters after the agent works against the benchmark. Compatibility findings are specific to the database engine, inspected SQL, and available metadata.

## Evidence supplied to an investigation

The future agent receives a source database snapshot, the selected dbt project's source files, a manifest, a catalog, and a proposed change. It can use read-only metadata and profiling tools when those are implemented. Public evaluation inputs include the starting constraint precondition for cases that relax NOT NULL.

Metadata identifies which project and snapshot it describes. A source's current database type and declared nullability must be inspected rather than guessed from prose. dbt's resource dependency map provides model-level lineage; column usage must also be checked in SQL expressions, aliases, joins, filters, aggregates, and intermediate CTEs.

## Investigation workflow

1. Validate the request and confirm the source column exists.
2. Verify that database and dbt metadata refer to the intended environment.
3. Find the selected downstream subgraph.
4. Inspect how the proposed column is used, including indirect dependencies.
5. Assess database compatibility and relevant data assumptions.
6. Return structured findings with SQL citations and dependency paths.

The future agent may choose tools adaptively within stages. The application will enforce stage outputs, read-only permissions, retry limits, and budgets. Phase 2 implements only evaluation infrastructure, not this agent loop.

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

The current release does not generate migrations, modify customer databases, or deploy changes. The evaluator alone changes disposable local database copies to verify expected impacts. A web interface and configurable database connections are later delivery phases.

## Acceptance criteria

Phase 1 is complete when inputs, outputs, classifications, scope, and assumptions are specified and machine-validated. Phase 2 is complete when both selected subgraphs build from original benchmark source rows, metadata is generated, expected case outcomes are checked through execution, and deliberately incorrect assessments fail the scorer.
