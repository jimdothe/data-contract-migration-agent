# Spider2 catalog expansion: version 1

The catalog extension adds **320 migration scenarios across 11 project families,
45 executable models and 6,207,495 source rows**. The original 12 TPCH/MRR pilot
cases remain unchanged and separate. These are generated migration requests on
real benchmark SQL/data, not official Spider tasks or leaderboard scores.

## Scope and selection

The pinned catalog at `cafb867313aab4e674652054198f383cf4018943` contains 68 task
entries. The audit groups these into 47 conservative named families. All selected
SQL/YAML files are checked against Git blob hashes. The existing starting-database
archive is checked against its recorded SHA256; gold databases are not used.

One task per family is attempted. Feasibility ordering interleaves split buckets
and considers smaller projects first, without consulting agent scores. This favors
manageable runnable subgraphs and is not representative coverage of the complete
catalog. The preparation audit records 12 built projects and 21 unsuccessful
attempts. Other catalog families remain unattempted in this expansion.

Only complete source/ref-based SQL closures are included. Upstream setup scripts,
arbitrary macros, package installation, hooks, seeds and incomplete target
completions are not executed or invented. Original declared raw tables are copied;
prebuilt model answers are not copied. Outputs are normalized to main-schema
tables; model config is removed and clock expressions are explicitly pinned to
2025-01-01. SQL changes and original/prepared hashes are recorded. Other project
models and upstream YAML tests are not claimed as reproduced.

The analytics-engineering project built, but its unchanged-rebuild control was not
reproducible. Its 30 proposed cases are excluded. Eligibility is frozen before
scoring so repeated retries cannot quietly cherry-pick a passing control.

| Split | Cases | Families |
| --- | ---: | --- |
| Development | 175 | Airbnb, airport, asset/trading, Divvy, flicks, maturity |
| Validation | 30 | Provider |
| Held-out family | 115 | Bike theft, playbook, retail, TICKIT |

Family assignment uses a fixed salted hash before case construction, with known
related names grouped together. TPCH/MRR stay in development. The held-out split
is locally constructed, not an externally blind benchmark. The validation set has
only one family, which limits conclusions. Shared boilerplate can still exist
across named families; this is not a semantic deduplication guarantee.

## What the cases test

Candidate requests are frozen before execution, selected deterministically across
operations and columns, without asking the rules baseline or an LLM which changes
will break. There are no repeated renames of the same column just to inflate the
case count.

| Category | Verified cases |
| --- | ---: |
| Column rename | 80 |
| Numeric to VARCHAR | 55 |
| INTEGER to BIGINT | 52 |
| Tighten NOT NULL | 67 |
| Relax NOT NULL with a permitted-null witness | 66 |

This version does not yet cover arbitrary type conversions, decimal precision,
metadata degradation or every SQL feature. Nullability scenarios use columns
without existing nulls. Relaxation scenarios establish NOT NULL in the public
starting copy, drop it, then introduce one NULL into an original row in a separate
oracle challenge. These challenges are recorded mutations, not original rows.

## Independent execution labels

Each project must pass two unchanged rebuilds. The evaluator applies the proposed
change in a disposable database, removes stale outputs, rebuilds in dependency
order and compares against the baseline using bidirectional `EXCEPT ALL` plus
output names/types. Resource failures, interrupted queries and I/O errors are not
valid contract-breaking labels. Immutable baseline hashes are checked afterwards.
The predictor's `ColumnAnalyzer` and classification rules are never consulted.

- Failed model or blocked descendant: `confirmed_breaking`.
- Changed output schema: `confirmed_breaking` under this suite's output-schema contract.
- Changed values with compatible output shape: `potentially_breaking`; no business invariant is invented.
- Unchanged DDL-only output: `compatible` for the inspected snapshot and scoped models.
- Unchanged permitted-null witness on a source-dependent model: `unknown`, because one witness cannot establish future safety.
- A model independent of that source with unchanged output: `compatible`.

INTEGER-to-BIGINT output widening with equal values is explicitly allowed by the
comparison policy. Other output type changes are considered schema differences.
Labels are automatically derived, not individually human-reviewed. Snapshot
compatibility is not a guarantee for new values or unobserved consumers. A wider
business-contract review remains necessary before production decisions.

Unknown reference labels are excluded from binary impact precision/recall; they
are not known negatives. Classification accuracy and whole-task success still
require the warranted `unknown` classification. Reporting compatibility against
an unknown reference is counted separately as `unwarranted_safe_count`.

## Reproduce and run

First acquire the original archive with `python -m dcma.acquire` if it is not
already cached. Then:

```sh
uv run python -m dcma.catalog
uv run python -m dcma.catalog_prepare --max-projects 12
uv run python -m dcma.catalog_oracle --per-project 30
uv run python -m dcma.benchmark --strategy rules --catalog-split all \
  --output .runs/catalog-rules.json \
  --summary-output reports/catalog-rules-summary.json
```

Use `--catalog-split development`, `validation` or `held_out_family` to run one
partition. The `workflow` and `react` strategies use the same suite when a model is
configured; a full expanded LLM sweep has not been run. Guarded LLM classifications
remain mechanically constrained, so their scores would not establish independent
LLM prediction ability. Start paid runs on development, not by tuning on held-out
results.

The lock binds the case/request files and portable source/SQL/dependency recipes,
not volatile dbt invocation IDs or absolute paths. Each run separately binds its
actual manifest and database fingerprints. Oracle caching is keyed by exact local
baseline/artifact hashes. New semantics or changed sources require a new suite
version, not silently editing frozen labels. Failed/incomplete preparations are
preserved and require explicit recovery before retrying.

Agent-loop time and end-to-end time are recorded separately; the latter includes
workspace loading, input validation and scenario preparation. No large source
databases are committed. Acquisition/build outputs stay under `.data/catalog/`.

## First untuned rules-baseline result

The initial expanded run completed all 320 assessments:

- Whole-task success: **218/320 (68.125%)**.
- Model classification accuracy: **88.51%** across 1,340 model classifications.
- Known false-safe model findings: **1**.
- Safe claims against unknown reference labels: **15**.
- Held-out-family task success: **87/115 (75.65%)**, with one known false-safe finding.
- Validation task success: **1/30**; the single validation family exposes substantial coverage gaps.

No predictor logic was tuned against these expanded results. The weak results are
retained rather than dropping difficult cases. A case is successful only when
every model classification, coverage, provenance and citation/path check passes.
Many models are unaffected: 1,103 reference classifications are compatible, 142
confirmed breaking, 73 potentially breaking and 22 unknown. Micro accuracy alone
therefore overstates how well the system handles migration risk.

Review `reports/catalog-rules-summary.json` for compact metrics,
`.runs/catalog-rules.json` for assessments and traces, and
`reports/catalog-oracle.json` for execution evidence. There is no claim of
production readiness, external blind generalization or superiority over another
agent from this run.

The oracle report deduplicates schemas into `schema_definitions`. Each
`before_schema_sha256`/`after_schema_sha256` points to the exact stored DESCRIBE
result; errors, row-difference counts and outcome statuses remain per case.
