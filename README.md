# Data Contract Migration Agent

[![Integration checks](https://github.com/jimdothe/data-contract-migration-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/jimdothe/data-contract-migration-agent/actions/workflows/ci.yml)

Assess the downstream risk of a proposed source-column **rename, type change or
nullability change** before an engineer deploys it. The agent inspects registered
dbt lineage, compiled SQL, schema-only counterfactual checks and read-only source
constraint checks, then returns model-level findings with dependency paths,
source citations and explicit uncertainty.

This is a **read-only change-risk assessment tool**, not a migration executor.
The full migration evaluation uses DuckDB. Live PostgreSQL 17 tests cover
read-only access, metadata/NULL inspection, cancellation and review gates.
PostgreSQL snapshot-wide consistency and schema/value counterfactual verification
remain unverified.

For a quick review, start with the [five-minute demo](docs/portfolio.md),
[measured results and limitations](reports/migration-refocus.md), and
[development guide](docs/development.md). The main product is migration-risk
assessment; the BIRD text-to-SQL work is a separate auxiliary experiment.

## Demo screenshots

A genuine local rules-mode investigation using the original upstream MRR demo
fixtures. No LLM or API key is needed. These screenshots show a read-only risk
assessment, not migration execution, deployment approval or benchmark accuracy.

### Rename risk overview

Renaming `subscription_periods.customer_id` to `subscriber_customer_id` identifies
two confirmed breaking models and one compatible model in the registered scope.
The deterministic review blocks deployment until the breaking findings are resolved.

![MRR customer ID rename with model-level risk counts and a blocking review decision](docs/assets/migration-rename-overview.jpg)

### Evidence behind a finding

Expanded SQL citations, the dependency path and schema-only verification show why
the rename breaks a downstream consumer. The schema check binds empty private
catalogs; it does not apply the rename to the source database.

![Expanded dbt SQL citations and schema-only binding evidence for the affected customer revenue model](docs/assets/migration-rename-evidence.jpg)

Follow the [five-minute walkthrough](docs/portfolio.md#five-minute-local-demo) to
reproduce the investigation locally.

## Main workflow

```text
Proposed contract change
  -> strict request and dbt/source consistency validation
  -> complete registered-model lineage and column-usage investigation
  -> conservative rules + isolated schema-only binding for rename/type changes
  -> registered read-only current-value comparison where policy permits widening
  -> current-source NOT NULL check when tightening nullability
  -> optional local LLM explanation with cited evidence
  -> validated assessment and deterministic engineer-review gate
```

| Finding | Meaning | Review consequence |
| --- | --- | --- |
| confirmed_breaking | A supported failure mechanism was identified | Block and resolve findings |
| potentially_breaking | Permitted values or changed behavior can affect consumers | Engineer review required |
| unknown | SQL, lineage, conversion or profiling evidence is incomplete | Engineer review required |
| compatible | No impact identified within the inspected scope/assumptions | Still requires deployment checks; never execution approval |

Review summaries are deterministic application policy, not a second LLM, an
execution oracle or proof of production safety. Unknown must not become safe.
The source-constraint gate is separate from model counts: an existing source NULL
blocks a NOT NULL change even if every registered model is independent and
compatible. A missing, malformed or incomplete source check requires review.

## What the checks establish

For supported DuckDB rename/type changes, the agent constructs **private, empty
in-memory catalogs** for the baseline and proposed source schema, then uses
`DESCRIBE` to bind registered compiled model SQL. Baseline output names, order
and types must first match the registered catalog; an invalid baseline is not
attributed to the proposed change. No customer rows are copied, no model query
results are generated from customer data and no customer DDL is applied.

The check distinguishes an actual binding failure from a changed output contract.
A changed output name/type does not mean the parent SQL failed to build or that
every child breaks. Descendants are checked against the resulting parent schema.
Successful binding alone does not prove value equality, cast feasibility,
NULL behavior or production safety. Unsupported constructs remain unknown.

The default per-project policy can accept **verified lossless signed integer
widening for the current snapshot** only after completed output-schema and
current-value checks. This is not blanket approval of integer/type changes,
decimal conversions, future values or fixed external type contracts. Set the
server-side project field `allow_lossless_integer_widening` to `false` for strict
output-contract review. The selected policy is visible in the UI and saved with
CLI, web and MCP assessments, including a versioned configuration fingerprint;
the browser cannot override it. The fingerprint identifies policy settings, not
whether verification succeeded.

The value probe is distinct from `DESCRIBE`: it runs allowlisted registered
queries read-only against current rows, comparing original/counterfactual results
with bidirectional `EXCEPT ALL` inside the database. It applies no migration or
customer DDL and copies no source rows. Only completion/difference facts—not raw
result rows—are exposed to the application/model. Incomplete checks do not
establish equality, and current equality is not a production-safety guarantee.

NULL inspection is a separate, fixed **read-only query** against the current
source. The existing bounded sample is still reported as a sample. A completed
`EXISTS(... WHERE column IS NULL ...)` check can establish current absence or
find a violation beyond that sample; it returns only a Boolean and count lower
bound, never source rows. Timeout/resource failure is incomplete, not clean.
Neither result proves future ingestion compatibility.

## Run locally without a model

```sh
uv sync --locked
# First-time fixture setup downloads original upstream data; it makes no LLM calls.
uv run python -m dcma.acquire
uv run python -m dcma.prepare
uv run dcma investigate --request examples/rename-request.json --strategy rules
uv run dcma serve --port 8863
```

Open <http://127.0.0.1:8863>. Select the project, source column and proposed change.
The rules strategy works without a model service or API key. Inspect risk counts,
dependency paths, SQL citations, source-constraint status, required checks,
limitations, traces and history. JSON exports retain structured verification
checks alongside the assessment, review and run metrics. Per-model expandable
verification separates binding/output-contract facts from recorded current-value
comparison facts. Missing historical checks are not treated as successful.
No customer databases are altered. First-time setup and cached integrity checks
are documented in [the migration environment guide](docs/legacy-migration.md).
Project and column browsing do not hash the database. Assessment runs still
establish and recheck complete local database fingerprints. Setup, source checks
and schema/value probes share the investigation's remaining deadline; expiry
cannot produce a validated assessment.

## Optional local Qwen explanations

Use a trusted local Ollama service with an already installed model. This project
does not download a model or silently fall back to a paid provider.

```sh
export DCMA_PROVIDER=ollama
export OLLAMA_MODEL=qwen3:8b
export OLLAMA_HOST=http://127.0.0.1:11434
uv run dcma investigate --request examples/rename-request.json \
  --strategy grounded --provider ollama --model qwen3:8b --num-ctx 32768 \
  --max-output-tokens 3400
uv run dcma serve --port 8863
```

The recommended `grounded` strategy collects evidence deterministically, then makes
one model call under a case-specific JSON schema: every registered model must appear
exactly once, and citations can only be IDs from the retrieved evidence. The staged
`workflow` and adaptive `react` strategies let the model choose further inspection
actions. All strategies use strict typed output and the same read-only allowlisted
tools. The UI requires per-run model-data consent. Local model configuration is
reported without making a model call. Model availability is checked only for a
consented run.

Final risk labels must agree with conservative mechanical analysis. The model
explains mechanisms and selects authentic source evidence; it cannot override
unknowns, invent a dependency path, approve a deployment or execute a migration.

On all 320 benchmark cases, grounded mode completed every case with a valid first
answer on both `qwen3:8b` and `llama3.1:8b`. The earlier `workflow` strategy failed
closed on 37% and 48% of cases respectively. These runs measure output reliability
and citation grounding, not independent classification accuracy. See the
[local LLM evaluation](reports/llm-evaluation-20261203.md).

Default migration-local settings: 16,384 allocated context tokens, thinking off,
2,400 output tokens/request, 90 seconds/request, 180 seconds/investigation and
60,000 total reported tokens. These are **unmeasured migration defaults**, not
the profile or scores from the separate BIRD analytics experiments.
Use `uv run dcma investigate --help` for explicit context, provider and budget options.
The app reads exported process variables; it does not automatically load `.env`.

## Evidence retrieval and MCP

Migration evidence retrieval is **lineage-first**: every registered model is
inspected before source-line selection. Compaction keeps every model's policy
finding, path, usage/uncertainty and authentic citations. If mandatory coverage
does not fit, it fails explicitly rather than quietly dropping a consumer.
Per-model `schema_check` facts retain binding status, output-contract changes
and the separate `build_failed` flag when the schema probe ran. Retrieval cannot
turn a changed output contract into a fabricated parent build failure.
When performed, separate typed `value_check` facts retain completion and
difference Booleans with sanitized reasons, never customer result rows.
No dense embeddings or vector service is required. Full evidence remains an
explicit comparison option. In grounded mode, retrieval kept all 320 cases within
a 32K context (full SQL fit 290), cut median input tokens by 28–30%, and raised
the share of citations that name the changed column from 67–76% to 97–100% on the
cases both modes completed. Labels come from rules either way, so this is a
grounding result, not a classification-accuracy gain.

An optional official-SDK stdio MCP server exposes registered migration inspection
and deterministic assessment tools, not the analytics agent's SQL execution tools:

```sh
uv sync --locked --extra mcp
uv run --extra mcp dcma-mcp
# For a registered customer project:
uv run --extra mcp dcma-mcp --config /absolute/path/projects.json
```

Tools include schema inspection, lineage, column tracing, source SQL, compact
evidence and `assess_change`. Source counts, the complete current-source NOT NULL
predicate and implicit registered current-value comparisons require separate
operator opt-in (`--allow-source-profile`). Without it, eligible default-policy
integer-to-BIGINT assessments/retrieval are rejected before a value query, while
metadata-only tools and strict-policy widening review remain available. Project
policy and source-read capabilities are discoverable through `list_projects`.
No raw rows, arbitrary SQL, file browser,
connection-string input, model generation or migration execution tool exists.
Built-in CLI/UI calls the same inspection components directly, not through MCP.
`uv run --extra mcp python examples/mcp_client.py` drives the server with the official
MCP Python client: it lists the seven read-only tools, then calls `lineage`,
`retrieve_evidence` and `assess_change` on the example rename request.

## Apache Iceberg sources and Hive migration readiness

Iceberg tracks columns by field ID and only allows certain type promotions, so a
column change can be safe for the table itself but still break downstream SQL, or the
other way round. The agent checks both and reports the stricter verdict.

```sh
uv sync --locked --extra iceberg   # only needed to read a live PyIceberg catalog
uv run dcma investigate --request examples/rename-request.json \
  --iceberg-metadata examples/iceberg/subscription_periods.metadata.json
# or: --iceberg-catalog <pyiceberg catalog> --iceberg-table main.subscription_periods
```

The output adds `table_format_check` and `combined_verdict`:

| Proposed change | Iceberg table | Example |
| --- | --- | --- |
| Rename | Metadata-only; data files stay readable | Downstream SQL by name is still reviewed |
| `int`→`long`, `float`→`double`, wider decimal precision | Metadata-only promotion | Partition or sort source columns need review |
| Any other type change | Rejected; needs a new column and rewrite | `int`→`string` blocks |
| Required→optional | Metadata-only, except identifier fields | Optional→required is rejected |

Rules cover format versions 1 and 2. Format-version-3 promotions and nested type
changes return unknown. If the dbt catalog type does not match the Iceberg field type,
the check returns unknown instead of a verdict.

To plan a move from Hive Metastore, pass a JSON export of the tables:

```sh
uv run dcma iceberg-readiness --hms-export examples/iceberg/hms-export.json \
  --project-id sales_dbt --dialect spark
```

Each table gets a status and a migration path. `ready` tables use Parquet, ORC or
Avro and can be registered in place. `rewrite_required` covers text, CSV, JSON,
SequenceFile, RCFile and Hive ACID tables. `blocked` tables have types Iceberg cannot
store, such as `uniontype`. Columns whose type changes on the way, for example
`smallint`→`int` or `char(3)`→`string`, are listed. With `--project-id`, the report
also lists them as ready-to-run type-change requests for the dbt lineage review.
The report reads metadata only and does not open data files or run a migration.

## Register existing customer dbt metadata

Use [examples/projects.json](examples/projects.json) with the project's existing
compiled `target/manifest.json`, `target/catalog.json`, source SQL and a server-side
connection environment variable. Then run:

```sh
uv run dcma serve --config /absolute/path/projects.json --port 8863
```

The browser selects registered IDs; it never receives or saves connection
strings. The app does not execute dbt macros, upload arbitrary projects, connect
to production from the browser or apply DDL. See [security boundaries](docs/security.md).

## Verification and evaluation

```sh
uv run --extra mcp pytest -q
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
node --check src/dcma/web/app.js
uv run python -m dcma.benchmark --strategy rules \
  --output .runs/migration-rules-new-run.json
```

Tests establish software behavior, not risk-prediction accuracy. Migration
evaluation measures exact assessment success, impact precision/recall, false-safe
findings, unknowns, source-evidence validity and coverage. The evaluator can alter
**disposable copies only** to establish outcomes; runtime inspection cannot.

Existing migration suites contain 12 development cases and a separate frozen
320-case expansion. Their SQL/data come from Spider2-DBT, but migration requests
and execution-derived labels are project-authored—not original Spider tasks or
official leaderboard scores. No new benchmark questions or labels are generated
by the migration refocus. Old reports are preserved. The current default accepts
only verified lossless current-snapshot signed integer widening, while projects
can opt out for strict output-contract review. Record that policy with every
measurement; do not reuse a score from a different source/policy configuration.
See the [migration focus report](reports/migration-refocus.md).

Current rules checkpoint: **289/320 exact migration assessments (90.3%)** and
**1,295/1,340 model classifications (96.6%)**, with zero known-breaking impacts
labeled compatible. Five compatible findings have unknown reference labels.
This is a tuned, project-authored catalog result, not unseen customer validation
or independent LLM accuracy; see the report for split scores and policy provenance.
The [November 4 followups](reports/migration-review-followups.md) fix two missed
lineage cases, retain this score in a fresh source-bound run, add live PostgreSQL
checks, and record a separate five-case public-project smoke check. The latter
is an inspected tutorial fixture, not blind customer evaluation.

## Scope and limitations

- dbt paths are model-level; column tracing is conservative and not complete
  cross-dialect lineage. Unsupported constructs and missing graph edges remain unknown.
- Supported tracing includes explicit static, single-value DuckDB `UNPIVOT`
  columns, duplicate/cardinality dependencies through `DISTINCT`, `GROUP BY ALL`
  and derived `COUNT(*)`, `DISTINCT ON` keys, simple DuckDB projection `UNNEST`
  row expansion, and named-window controls. Recursive/nested `UNNEST` and
  unresolved table/lateral expansion shapes remain unknown. Physical table references
  must resolve uniquely; ambiguous identities and subquery/parameter
  `LIMIT`/`OFFSET` remain unknown. Ordinary `PIVOT`, dynamic and multi-value
  `UNPIVOT` are outside supported coverage.
- Schema-only binding supports allowlisted DuckDB syntax, including narrowly
  recognized bounded literal integer series and source-independent literal
  date-spine recursion. General recursive SQL, dynamic table functions, external
  files and unregistered relations are not supported.
- Non-dbt consumers, production ingestion, dashboards and external services are
  outside the registered scope unless explicitly integrated later.
- Source profiles remain bounded samples. Only a completed full-source NULL
  predicate establishes current absence; neither samples nor that predicate
  prove future ingestion or migration safety.
- Citations prove source authenticity, not the semantic entailment of an explanation.
- No automated dbt patching, migration execution, remote multi-tenant deployment
  or production-readiness claim is made.

## Preserved auxiliary analytics experiment

The BIRD read-only text-to-SQL implementation remains under `src/dcma/nlq/`, with
its `bird-agent` and `bird-agent-mcp` entry points and unchanged data/results.
It is **not** the migration-risk product, and BIRD result-match EX is **not**
migration-risk accuracy. See [analytics architecture](docs/bird-project.md),
[its frozen measurements](reports/bird-v3-measurement.md) and
[metadata RAG/MCP](docs/rag-mcp.md). No new analytics/model experiments are started
as part of this refocus.

Further detail: [specification](docs/v1-spec.md),
[implementation status](docs/implementation-status.md),
[migration architecture](docs/migration-workflow.md),
[portfolio walkthrough](docs/portfolio.md), [evaluation policy](docs/evaluation-plan.md),
[third-party provenance](THIRD_PARTY.md).
