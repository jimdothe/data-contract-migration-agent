# RAG/MCP implementation verification

Verified locally on 2026-10-31 in the isolated `Data Contract Migration Agent RAG MCP`
checkout. The original project and the actively measured Grounding V2 code,
dependencies, settings, artifacts and database bytes were not changed. No model
inference, embedding-model download, paid API call, commit or push was performed
for this implementation. Protocol tests launch only temporary local MCP subprocesses.

## Delivered

- Metadata-only BM25 retrieval and optional local BM25/cosine reciprocal-rank
  fusion, whole-schema hydration, verified relationship expansion, stable
  citations, corpus fingerprints, byte bounds and explicit dropped context.
- RAG workflow across CLI, local API and benchmark runner, with equal initial
  retrieval settings for both strategies, bounded adaptive probes and typed plans.
- Explicit embedding consent/configuration, loopback-only installed-model
  attestation, mutable-tag rechecks, batch/token/deadline/vector limits, separate
  usage accounting and no silent lexical fallback.
- Optional official MCP SDK 2.3.0 stdio server. Default metadata/validation tools;
  row lookup/query execution require explicit operator opt-in. Fixed registered
  database IDs, typed schemas, safe SQL adapter, bounded concurrency/output/cache,
  and no arbitrary-path, shell, file or database-registration tools.
- Shared compact model-facing context projection. It preserves every hydrated
  schema fact and source association while avoiding repeated rank/excerpt metadata.

## Local checks

```sh
BIRD_DATA_ROOT="$PWD/.data/bird-mini-dev" uv run --extra mcp pytest -q -rs --tb=short
uv run --extra mcp ruff check .
uv run --extra mcp ruff format --check .
node --check src/dcma/nlq/web/app.js
git diff --check
uv build
```

**800 passed, 1 skipped**; the skip requires a live PostgreSQL test connection.
Lint, format, JavaScript syntax, whitespace and source/wheel builds passed locally.
No GitHub Actions result is claimed. MCP-extra installation is included in the
existing CI configuration; full legacy integration tests require their publisher caches.

The official SDK client passed in-memory and real stdio subprocess tests, including
denied writes, attachments and filesystem functions, output schemas, resource
discovery, registry isolation and opt-in row access. An additional real BIRD
`financial` metadata round trip discovered tools, retrieved cited context and
compiled `SELECT 1` without LLM or embedding calls. All 11 local registry paths
were rebased to this checkout's independent database copies.

## Offline retrieval measurement, not answer accuracy

The [compact-context diagnostic](bird-rag-bm25-sample100-compact-context.json)
uses the existing frozen 100 original BIRD questions. Reference SQL is parsed
only evaluator-side for scope-resolved table labels, never given to retrieval.

- 100 selected IDs; all 100 reference table-label sets resolved; no retrieval errors.
- **202/224 required table occurrences retrieved (90.18% micro recall)**.
- **81/100 questions had every required table retrieved**; 22 missing and 190
  extra table occurrences remain. These are schema-label metrics, not correct answers.
- Model-facing schema feedback totals **1,023,818 bytes versus 1,428,340 bytes**
  for full compact schemas: **28.32% less in aggregate**. Per-question median
  byte ratio is 0.7798; p95 is 1.0715, so not every query saves context.
- Warm per-database BM25 retrieval plus projection: median about 1.82 ms,
  p95 about 3.19 ms. Index setup is reported separately; these are not end-to-end
  LLM latencies or production performance guarantees.
- No generation/embedding calls or SQL-answer execution accuracy measured.
  Earlier verbose-packet diagnostics remain separate historical artifacts.

Hybrid vector behavior is verified with fake transports/vectors, not a live
embedding-model experiment. Native Qwen RAG answer accuracy must be measured in
a fresh separately fingerprinted run after the current V2 benchmark. Public
development-set exposure and sequential/cache-sensitive timing must be disclosed.

See [usage and limitations](../docs/rag-mcp.md).
