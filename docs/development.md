# Development and commit workflow

## Local setup and checks

```sh
git clone https://github.com/jimdothe/data-contract-migration-agent.git
cd data-contract-migration-agent
uv sync --locked --extra mcp
uv run python -m dcma.acquire
uv run python -m dcma.prepare
uv run --extra mcp pytest -q
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
node --check src/dcma/web/app.js
node --check src/dcma/nlq/web/app.js
uv build
uv run python scripts/check_dist.py dist
```

The acquisition step downloads checksum-pinned original upstream fixtures; it
requires network access. Some integrations are skipped unless their separate
dataset or live PostgreSQL connection is configured. Tests do not require a model
or paid API calls. A skipped integration is not a successful integration check.

The separate PostgreSQL CI job provides a disposable PostgreSQL 17 service and
runs `tests/test_postgres_integration.py` and `tests/test_adapters.py`. To run
those locally, set `DCMA_TEST_POSTGRES_URL` to a disposable test database. Tests
create and remove only their own random schemas; runtime calls use the read-only
adapter. Do not configure a customer database for these fixture-building tests.

The optional pinned public-project smoke check is separate from the frozen
Spider catalog:

```sh
uv run python scripts/validate_external_project.py \
  --output .runs/external-project-new-run.json
```

Choose a fresh output path for every measurement. First-time setup downloads
ten Git-blob-verified Jaffle Shop Classic files, preserves their Apache-2.0
LICENSE, and runs installed dbt-duckdb against disposable local data. The lock
declares five requests and their expectations before assessment. Separate
generated metadata registers the project's original seeds as sources; the
execution oracle mutates copies and compares rebuilt results. This inspected
tutorial-project smoke check is not blind customer evaluation or LLM accuracy.
Its report records source, runner, dependency, plan and fixture provenance.

The historical five compatible/unknown-reference findings have a read-only
artifact audit, with no reference relabeling or rescoring:

```sh
uv run python scripts/audit_migration_unknowns.py \
  --run .runs/migration-verified-widening-final/rules320.json \
  --output .runs/unknown-reference-new-audit.json
```

The benchmark host records setup in `end_to_end_seconds` separately from agent
execution. Its fixture preparation and suite-wide provenance collection are not
part of the runtime agent's deadline.

## Reviewable changes

- Work on one behavior per branch and commit: a feature, a regression fix,
  a frozen benchmark artifact update, or documentation for a completed change.
- Include relevant tests and explain the failure/safety mechanism in the commit
  body. Keep generated benchmark artifacts separate from implementation changes.
- Run scoped checks during development, then the full applicable suite before
  publishing. Changes to optional interfaces should include CLI/API/MCP checks.
- Do not backdate commits or manufacture development sessions. The initial
  benchmark foundation predates the feature-by-feature publication checkpoints;
  commit dates record when changes were committed, not when every line was written.
- Keep databases, model weights, `.env`, local histories, caches and build output
  out of Git. Review staged filenames and content; do not blindly add local runs.

## Measurement integrity

Existing benchmark requests, labels, selections and original source database bytes
are frozen. Never change them to improve a reported score. Use new create-only
output paths for a measurement and record code, policy, input and dependency
provenance. Historical build locks identify fixture preparation, not the runtime
used by a later solver. Do not silently regenerate a historical catalog with a
new lock and describe it as the same experiment.

The measured migration checkpoint is deterministic application accuracy. RAG
retrieval checks, software tests and configured model transports are not model
answer-quality measurements. Any new model experiments require explicit scope
and budget; do not run them as part of CI or release verification.

For auxiliary BIRD holdout experiments, explicitly enumerate every relevant
history checkout. The scripts deliberately fail if history scope is omitted;
they do not assume that one local folder contains every previously seen question.

## Licensing and third-party material

Jim He's project-authored code is licensed under [MIT](../LICENSE). The complete
upstream Spider2 notice is retained in [NOTICE](../NOTICE). Data and model weights
retain their own licenses; see [THIRD_PARTY.md](../THIRD_PARTY.md). They are not
bundled or relicensed by this repository.
