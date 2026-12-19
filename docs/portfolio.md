# Portfolio walkthrough: Data Contract Migration Agent

## The problem

A data engineer proposes a source-column rename, type change or nullability
change and needs to know which downstream dbt models could break, why, and what
evidence or checks are missing. This project supports that review. It does not
execute or approve a production migration.

## Five-minute local demo

See the [investigation screenshots](guide.md#demo-screenshots) for a recorded view of
the rules-mode MRR rename investigation before running it locally.

1. Follow the [fixture setup](guide.md#run-locally-without-a-model) with original TPCH/MRR fixtures and start
   `uv run dcma serve --port 8863`.
2. Select MRR, `subscription_periods.customer_id`, and a column rename. Use rules
   first so the inspection works without an LLM service or API key.
3. Show the proposed change, affected models, four classification counts,
   dependency paths, exact SQL citations and the blocking engineer-review gate.
   Expand schema-only verification to distinguish binding failure from an exact
   before/after output-name/type change; no customer rows were copied or model
   results executed by that check.
   Separately show current-value facts for a supported widening and the project's
   recorded compatibility policy; those registered read-only result comparisons
   return no raw customer rows and do not apply a migration.
4. Contrast a consumed type change or NOT NULL tightening. Explain that unknown
   is not compatible. Show the separate current-source constraint gate: a
   completed read-only NULL predicate can block a source constraint even when
   model findings are independently compatible. A clean bounded sample cannot
   substitute for that check, and neither proves future ingestion safety.
5. Show scope/fingerprints, required checks, trace/history and the JSON export.
   Explain that external consumers and production rollout remain an engineer's responsibility.
6. Optional, separately approved model demo: start an installed local Qwen through
   Ollama, choose staged workflow and consent to SQL/metadata access. Labels remain
   mechanically constrained; the model explains and selects evidence. Offline
   scripted responses are not a live model demo or a model-quality result.

## Resume entry supported by implementation

**Data Contract Migration Agent — dbt Change-Risk Analysis**

*Python, dbt, DuckDB, SQLGlot, FastAPI, Ollama, MCP*

- Built a read-only agent to assess downstream dbt impacts from source-column
  renames, type changes and nullability updates.
- Combined dbt lineage, column/control dependencies and isolated DuckDB schema
  binding to produce model-level risk findings with dependency paths, exact SQL
  citations and explicit uncertainty; guarded local-model explanations remain optional.
- Developed execution-backed evaluation on original upstream SQL/data using
  disposable database snapshots, with runtime evidence isolated from expected outcomes.
- Measured 90.3% exact assessment accuracy across 320 project-authored migration
  cases; detected 215/215 known impacted-model findings with none labeled compatible.

These describe implementation, not production adoption or demonstrated LLM
superiority. Local Qwen, compact migration evidence and migration MCP now exist,
but no new live migration-model accuracy is claimed. Do not include repository
test counts as a headline resume result, imply all column lineage/dialects are
supported, or call the tool an automated migration executor.

The measured bullet is a deterministic application result on a tuned local
catalog. Five compatible findings still have unknown reference labels; local
held-out-family exact success is 92/115 (80%). Keep these limitations available
in an interview and do not imply an official Spider score or blind customer result.

## Evaluation story

The frozen migration suites have 12 pilot cases and a separate 320-case expansion.
Requests and execution-derived labels are project-authored; original source SQL/data
are upstream Spider2-DBT. These are not official Spider tasks or unseen leaderboard
results. Prefer exact scope, false-safe findings, unknowns, evidence validity and
impact recall over a decontextualized percentage.

The default policy accepts only verified lossless signed integer widening for the
current snapshot, with completed output-schema and current-value checks. Strict
projects can disable that acceptance. Compare measurements only when their
source/policy provenance is stated; do not alter frozen labels to fit predictions.
See [the current refocus report](../reports/migration-refocus.md).

Lossless source values alone are not a downstream business contract. Current
verification does not cover future data, decimal conversions or fixed external
type consumers, and no review authorizes deployment. Supported SQL examples
include static single-value DuckDB `UNPIVOT` and duplicate/cardinality controls,
not arbitrary pivots, dynamic transformations or complete column lineage.

## Separate analytics experiment

The BIRD read-only text-to-SQL work remains an auxiliary project component.
Its question-answer result-match scores do not measure migration-risk accuracy.
Do not merge those metrics with migration scores or claim the current migration
tool's capabilities were proven by BIRD. The old analytics results and their
limitations remain in [the frozen measurement report](../reports/bird-v3-measurement.md).

These bullets describe the recorded checkpoint. Publishing the repository does
not edit a resume PDF or submit a job application.
