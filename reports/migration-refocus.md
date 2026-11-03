# Data Contract Migration Agent: verified prototype checkpoint

Measured November 2, 2026, America/Los_Angeles. Raw run timestamps are UTC
(`2026-11-03T07:22:16.912377+00:00` to `07:23:29.320564+00:00`).

## Result

The frozen rules application achieved **289/320 exact assessments (90.31%)** and
**1,295/1,340 correct model classifications (96.64%)** on the existing migration
catalog. It detected all 215 known impacted-model findings: TP 215, FP 0, FN 0,
impact precision/recall 100%. None of those known impacts was labeled compatible.

This is a reasonable local prototype checkpoint, not production-wide safety or
independent LLM accuracy. There are still **five compatible predictions against
unknown reference labels**, out of 22 unknown references; these are not counted
as known-impact false positives. There are 23 predicted unknown findings overall.
All 320 investigations completed without a run failure.

| Partition | Exact assessments | Model classifications | Interpretation |
| --- | ---: | ---: | --- |
| Development | 168/175 (96.00%) | 822/835 (98.44%) | Tuned development data |
| Former validation | 29/30 (96.67%) | 29/30 (96.67%) | Promoted to diagnostic development during this round |
| Local held-out families | 92/115 (80.00%) | 444/475 (93.47%) | Individual errors not used for tuning this round; aggregate scores repeatedly observed |
| All | 289/320 (90.31%) | 1,295/1,340 (96.64%) | Local catalog result, not an external blind score |

Exact success requires every model label, complete registered coverage, valid
citations/paths and snapshot fingerprints—not merely an executable query.
Model-level accuracy compares the four structured risk labels, not SQL strings.
The new value check separately compares complete SQL result multisets with
bidirectional `EXCEPT ALL`, preserving duplicates and NULLs and ignoring row order.

The 320 requests and execution-derived labels are project-authored. Their
upstream SQL/data come from Spider2-DBT; they are not official Spider tasks,
original BIRD questions or a leaderboard score. No cases, labels, benchmark
selections or source databases were regenerated or edited in this round.

## What improved

- Tracing now handles positional `UNION ALL`, static single-value `UNPIVOT`,
  duplicate/cardinality controls and consumed relational dependencies. Unsupported
  syntax remains unknown.
- Isolated empty-catalog binding distinguishes a build failure from an output
  contract change. A changed parent output does not automatically mean every
  descendant fails to build.
- A full current-source NULL predicate is separate from sampled profiles and
  downstream model counts. Failure/incomplete is never treated as clean.
- The approved default accepts signed source integer widening to BIGINT only
  with eligible downstream output schemas and completed current-value equality.
  Decimal/precision/name changes are not accepted by that policy. Set the
  server-side project field `allow_lossless_integer_widening` to `false` for
  strict fixed-type contract review.
- Internal comparisons use registered, validated, read-only SELECTs, not model
  generated SQL or customer DDL. Actual inlined schemas must match the schema
  proof. Opaque views, custom function/macro overrides and ambiguous multi-catalog
  remapping fail closed, including apparently unused/independent paths.
- The 512 MB/no-spill limit and bounded deadlines remain in force. Memory-limited
  comparisons remain incomplete; no extra RAM, disk spill or model inference was
  used to force a favorable result.
- The web UI/history/export exposes the recorded policy, schema-only evidence,
  current-value evidence, source-constraint gate and non-authorizing review.
  MCP uses the same boundaries; implicit current-value reads require explicit
  operator opt-in. Typed evidence compaction preserves complete model scope.

## Comparison and scope

| Earlier checkpoint | Exact assessments | Known-impact false-safe findings |
| --- | ---: | ---: |
| Historical original catalog rules | 218/320 (68.13%) | 1 |
| Conservative refocus checkpoint | 180/320 (56.25%) | 0 |
| Strict-widening quality checkpoint | 232/320 (72.50%) | 0 |
| Current verified-widening policy | 289/320 (90.31%) | 0 |

These use the same frozen cases, but not identical solver versions, dependencies
or compatibility policies. The user explicitly approved the new widening default.
The +17.81 percentage-point change from 232/320 reflects combined SQL-support,
verification and policy changes, not an isolated RAG/MCP or LLM treatment effect.
Paired case outcomes against that checkpoint are 231 correct in both, 58 newly
correct, one regression and 30 incorrect in both. The regression is retained,
not removed from the denominator or silently relabeled.
Earlier failed and invalid intermediate artifacts remain preserved and are not
used as current release evidence.

No live model inference was performed: input/output tokens, API cost and model
calls were zero. Optional local Ollama explanations are implemented and tested
with scripted providers, but have no new migration-model quality measurement.
The separate BIRD analytics experiments do not measure migration risk.

## Verification and reproducibility

- Independent arithmetic/coverage/evidence audit: exact ordered 320 case IDs,
  all 1,340 citations and dependency paths authentic, all 11 base project
  fingerprints intact, all 50 solver/web/dependency source files unchanged,
  project policy unchanged throughout every case; integrity valid.
- Final full artifact: `.runs/migration-verified-widening-final/rules320.json`.
  [Shareable metrics and provenance](migration-verified-widening-final.json).
- Frozen source aggregate:
  `d6ee5942c87fa20929783ad1c4bc93e4dff009cc5aa3e0e34a8105b4ef1d02e5`.
  [Exact 50-file source snapshot](source-snapshots/migration-risk-d6ee5942c87f-portable-source.tar.gz).
  This snapshot excludes tests, reports, data, weights and external services;
  hashes are provenance, not a hermetic execution attestation.
- A wheel was built offline and its 48 packaged source/assets matched those
  frozen source bytes; CLI and MCP entry points were verified. It is saved under
  `dist/migration-d6ee5942c87f/` locally.
- Final software checks: 1,714 passed, three optional integrations skipped
  (live PostgreSQL and two BIRD-cache environment integrations); Ruff, formatting
  and both JavaScript syntax checks passed. These are software checks, not accuracy.
- Real MCP stdio tests verified default denial and opt-in value checks with
  unchanged database bytes. The local API and browser history displayed a
  completed, zero-model-call MRR widening with separate schema/value facts.
- Median assessment latency 0.095 s; nearest-rank P95 0.485 s. Including setup,
  median 0.1185 s and P95 0.634 s. These are local deterministic measurements,
  not model latency or a general performance guarantee.

Disposable NOT NULL scenario copies were cleaned by the existing runner after
scoring. Their runtime fingerprint attestations remain, but their deleted bytes
cannot be independently rehashed afterward. Original project databases remain
unchanged. All twelve protected suite/oracle/legacy-result files retain their
pre-refocus hashes. [Machine-readable handoff](migration-refocus-verification.json).

## Remaining work before stronger claims

Investigate the five unknown-reference/compatible disagreements without silently
changing labels, improve resource-bounded coverage without weakening exactness,
and evaluate a frozen policy on an independently collected, previously unseen
dbt/customer migration corpus. Live PostgreSQL, external consumers, future data,
production rollout/authorization and hosted multi-tenant security remain outside
this checkpoint. No actual migration, public push, commit or resume change was made.
