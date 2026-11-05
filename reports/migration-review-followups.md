# Migration review followups

Verified November 4, 2026, America/Los_Angeles. This checkpoint updates the local
prototype; it does not establish production or independent LLM accuracy.

## Correctness and runtime changes

- `DISTINCT ON` keys retain row-membership dependencies even when downstream
  queries discard them. Simple DuckDB projection `UNNEST` inputs also retain
  their row-count effects. Unsupported expansion shapes remain unknown.
- Synthetic dbt regressions exercise subquery, CTE and registered-parent paths.
  The reproduced NULL witnesses change counts from 2 to 1 and 3 to 0; both now
  produce `potentially_breaking` findings and require review.
- Rules, workflow, ReAct, web and MCP assessment exports preserve the same
  versioned compatibility-policy description and configuration fingerprint.
- Project/column browsing skips full database hashing. Metadata-only workspaces
  cannot produce assessments; assessment fingerprints and final freshness checks
  remain mandatory.
- Runtime setup, chunked hashing, probes, source checks and model requests share
  an absolute monotonic deadline. Token preparation and completion callbacks
  cannot return a validated assessment after expiry. Cancellation remains
  process-local, with cooperative filesystem/parser checks and whole-second
  PostgreSQL connection timeouts.

## Verification

The full software suite passed **1,802 tests**, with 15 integrations skipped in
the invocation without PostgreSQL configured. A separate run against disposable
PostgreSQL 17 passed **43 adapter/integration tests**, including all 13 of those
PostgreSQL skips. The two remaining unconfigured tests concern auxiliary BIRD
metadata. Tests cover refused writes, bounded samples, a NULL beyond the sample,
complete NULL predicates, actual query cancellation and end-to-end review gates.
Source rows and schemas remain unchanged by application operations.

Ruff lint/format checks and both JavaScript syntax checks passed. Wheel and source
distribution builds passed the distribution audit: software/third-party notices
present, local databases/configuration/history excluded. CI now includes a
health-checked PostgreSQL service job; its new remote run has not been executed
as part of this local change.

## Frozen catalog remeasurement

The [fresh 320-case run](migration-review-rules320.json) completed all cases:
**289/320 exact assessments**, **1,295/1,340 correct model classifications**,
zero known false-safe findings and five compatible predictions against unknown
reference labels. Source, registered-project and policy integrity checks passed.
The measured solver aggregate is
`d05b14ddf01a93cafe24d26e7c649c36dedacc8122ed1ff69395e28a86f63e17`.
The original cases, oracle labels, prepared data and historical reports were not
changed. This remains a tuned, project-authored catalog measurement.

The [unknown-reference audit](migration-review-unknown-audit.json) explains all
five historical disagreements. `retail001.dim_datetime` uses `InvoiceDate`; the
changed columns are `Country`, `InvoiceNo`, `UnitPrice`, `Quantity` and `StockCode`.
The frozen oracle assigns unchanged NULL witnesses to `unknown` using model-level
reachability, while the solver reasons about consumed columns. The audit retains
all five disagreements and does not relabel them or infer general future safety
from a single unchanged witness.

## Separate public-project validation

The [Jaffle Shop Classic smoke check](migration-review-external.json) uses pinned
official SQL/CSV seeds, native dbt-duckdb preparation, separate seed-to-source
registration metadata, and five requests declared before assessment. All five
cases and 25 model classifications matched the predeclared expectations and
independent disposable mutation/rebuild observations. Solver, runner, dependency,
plan and fixture integrity checks passed; no model calls were made.

This is one inspected public tutorial project. It does not constitute blind
customer validation, broad external generalization, an official benchmark or
LLM accuracy. PostgreSQL snapshot-wide consistency, PostgreSQL schema/value
counterfactual verification, non-dbt consumers and production rollout remain
outside this checkpoint. Reproduction commands are in the
[development guide](../docs/development.md).
