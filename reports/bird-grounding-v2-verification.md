# Grounded V2 offline verification

Verified on 2026-10-30 in the isolated `Data Contract Migration Agent Grounding V2`
checkout. The original checkout and its in-progress Qwen3 experiment were not
modified. No V2 inference experiment, paid API call, commit, or push was performed.

## Implemented

- Checksum-pinned original BIRD schema descriptions, examples, and relationship
  hints, aligned to inspected runtime identifiers. Metadata is parsed, not executed;
  the metadata loader does not read annotations or reference SQL.
- Exact database-byte verification before attaching publisher semantics through
  the standalone CLI or API. Generic customer databases use native metadata.
- Equal upfront schema/catalog facts for grounded single-pass and agent workflows.
- Bounded typed SQL plans, read-only compile checks, execution, and repair, with
  targeted value lookup and duplicate-probe caching.
- Append-only context and observed-prefix token estimates, final-generation
  reservation, and immediate failure when model usage is unknown.
- Explicit workflow/provenance fingerprints and checkpoint incompatibility checks.
  Local thinking/sampling controls are optional; Qwen defaults remain unchanged.

## Checks

```sh
BIRD_DATA_ROOT="$PWD/.data/bird-mini-dev" uv run pytest -q -rs --tb=short
uv run ruff check .
uv run ruff format --check .
node --check src/dcma/nlq/web/app.js
git diff --check
uv build
```

- **606 passed, 1 skipped**. The skip requires a live PostgreSQL connection.
  One existing Starlette/httpx deprecation warning remains.
- Lint, formatting, JavaScript syntax, whitespace, and package builds passed.
- Built wheel includes the final V2 modules, publisher source lock, and UI assets;
  the packaged V2 module bytes match the source files.
- All 11 original database catalogs and both strategies passed a first-prompt
  capacity regression using a short software-fixture request and the actual
  runtime-budget message: conservative input estimate plus 2,400 output tokens
  fits a 40,960-token context. This does not guarantee arbitrary requests fit.
- Integration checks forbid annotation access and HTTP transport during that
  capacity regression. Other tests verify no gold reaches solver inputs, exact
  metadata/database association, read-only SQL safety, bounded repair, and strict
  checkpoint identity.
- Dependency manifests match the frozen original checkout; no dependencies added.
- The copied local connection registry was rebased and checked: all 11 entries
  resolve to database copies inside the V2 checkout, not the original experiment.

## What these results do not establish

No V2 accuracy, latency, or token-efficiency improvement has been measured.
Passing plan/SQL validation means observable structural checks and successful
execution, not business correctness. The original evaluation remains separate.

After the original run completes, use an excluded debug question for a native
protocol smoke test, then a fresh output directory for the frozen paired
comparison in [the V2 guide](../docs/grounding-v2.md). The existing 100 questions
informed development, so that comparison is not an unseen holdout evaluation.
