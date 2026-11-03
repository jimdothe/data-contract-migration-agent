# Opt-in metadata RAG and MCP

This separate checkout adds `--workflow rag`; legacy and grounded defaults stay
unchanged. RAG is an engineering experiment, not an established accuracy gain.
Existing legacy and V2 measurement files/checkpoints must not be overwritten.

## Retrieval contract

The corpus contains registered SQLite schemas and, only with explicit published
grounding, checksum-pinned BIRD schema descriptions/examples. It excludes benchmark
questions, reference SQL, correctness labels, previous answers, and query history.
The current question/evidence is the retrieval query, not a stored corpus record.
Native schema and publisher relationship hints retain distinct provenance.

Both `single_pass` and `agent` begin with the same retrieval algorithm, settings,
metadata facts, and table inventory. They receive a bounded subset of schema
context, not the complete catalog. The agent may retrieve or reveal additional
schema within its exploration/tool/token/deadline caps. Consequently equal initial
context and equal caps do not imply identical final context, turns, or compute.
Typed plans and read-only SQL checks remain required; successful execution still
does not establish business correctness.

The default backend is local BM25 lexical retrieval. It does not construct an
embedding model, call an embedding service, download models, or write an index.
Hybrid retrieval combines BM25 with local embedding cosine ranks using reciprocal
rank fusion. It requires an explicitly named, already installed embedding-capable
model on a trusted loopback Ollama endpoint. A missing model, unsupported endpoint,
invalid vector, unknown token usage, or failed identity check fails closed; there
is no automatic pull or silent lexical fallback.

Options are validated and bound to checkpoints:

| Option | Default | Accepted values |
| --- | --- | --- |
| `--retrieval-backend` | `bm25` | `bm25`, `hybrid` |
| `--retrieval-top-k` | `4` | Integers `1..10` |
| `--retrieval-max-bytes` | `24000` | Integers `4096..60000` |
| `--embedding-model` | Unset | Required for hybrid; rejected for BM25 |

These options are rejected outside `--workflow rag`; omission leaves other
workflows unchanged. `--top-k` is a separate generation-sampling control, not a
retrieval setting. On the standalone CLI, `--ollama-host` selects the explicit
native host and is also used for hybrid embeddings. Otherwise `OLLAMA_HOST` or
`http://127.0.0.1:11434` is used. Only local, already installed models are supported.

## Standalone query

These examples describe opt-in usage; they have not been run as part of setup.
Use your existing database and a question supplied by its user:

```sh
uv run bird-agent query \
  --database /absolute/path/customer.sqlite \
  --question "A customer-provided business question" \
  --provider ollama --model qwen3:8b \
  --workflow rag --retrieval-backend bm25 \
  --retrieval-top-k 4 --retrieval-max-bytes 24000 \
  --allow-model-calls
```

For hybrid, additionally select
`--retrieval-backend hybrid --embedding-model YOUR_INSTALLED_EMBEDDING_MODEL`.
Do not pass an embedding model with BM25. Generic customer databases use native
metadata, without inferred BIRD semantics. For an exact original BIRD snapshot,
explicitly add `--grounding published --metadata-root "$BIRD_DATA_ROOT"` and
`--database-id BIRD_DATABASE_ID`. Both the metadata and database bytes must match
the pinned publisher artifacts; a matching ID/schema is insufficient.

## Separately measured comparison

Point to the existing acquired publisher cache. Use a fresh output directory and
retain the original ID-only selection manifest; no questions or labels are created.

```sh
export BIRD_DATA_ROOT="/absolute/path/to/existing/bird-mini-dev"
uv run python scripts/run_local_bird_benchmark.py \
  --root "$BIRD_DATA_ROOT" \
  --selection benchmarks/bird-qwen3-sample100.json \
  --workflow rag --grounding published \
  --retrieval-backend bm25 --retrieval-top-k 4 --retrieval-max-bytes 24000 \
  --output-dir .runs/rag-bm25-sample100 \
  --allow-model-calls
```

For a hybrid comparison, replace the backend and supply the installed embedding
model, using another fresh output directory. Native benchmark preflight attests
local model digest/version/capability without sending corpus text for inference.
Each query then constructs its own cold embedding corpus: there is no shared
in-memory/global vector index. This corpus-indexing cost, query-vector requests,
and any adaptive probes are included in that run's timing and reported embedding
input tokens/calls. Embedding usage counts against the overall inference-token
budget. Text input/output token fields keep their original meanings; the report
also includes `total_inference_tokens` and usage-completeness indicators.

The paired runner applies the same original IDs, retrieval settings, grounding,
and run caps to both strategies (60,000 overall tokens, 180 seconds, 90 seconds per
text request, 2,400 maximum text output tokens). Sequential runs are not randomized
or cache-controlled; model loading, service overhead, and thermal state affect
latency. It records these limitations. A zero local API fee excludes hardware,
electricity, and runtime costs.

Resume only with the original options and `--resume`. Checkpoints bind retrieval
configuration, embedding identity, publisher metadata revision/hash, selected IDs,
database bytes, budgets, provider settings, code, dependencies, and runtime. Stored
failures/abstentions remain recorded and are never retried to inflate a score.

Report valid-evaluation status, the original selected denominator, strict EX,
failures/abstentions, latency, text/embedding usage, and any missing usage. Strict EX
compares full result-row sets rather than SQL spelling; publisher semantics ignore
row order and duplicate multiplicity. Offline tests, retrieved citations, typed
plans, and executed SQL are not accuracy results. This experiment was informed by
earlier development-set error analysis; rerunning that selection is not an unseen
holdout or a generalization claim. No RAG accuracy improvement has been measured
by the implementation tests.

## Offline retrieval diagnostic

An offline diagnostic is available without any generation or embedding calls:

```sh
uv run python scripts/audit_schema_retrieval.py \
  --root "$BIRD_DATA_ROOT" \
  --selection benchmarks/bird-qwen3-sample100.json \
  --output reports/my-fresh-retrieval-audit.json
```

The [frozen 100-question compact-context BM25 audit](../reports/bird-rag-bm25-sample100-compact-context.json)
used published grounding, top-k 4, and a 24,000-byte retrieval payload cap.
All 100 original references resolved and all retrievals succeeded. It hydrated
202/224 reference-required tables (90.18% micro recall), with every required table
present for 81/100 questions. It missed 22 table exposures, included 190 extra
table exposures, and truncated 10 retrievals. Gold SQL stayed evaluator-side for
SQLGlot scope-derived table labels; it was not executed or given to retrieval.
The report contains IDs and table metadata, not duplicated questions or SQL.

The exact model-view feedback was 8,886 bytes median versus 12,544 for full
compact schema feedback. The median per-question byte ratio was 0.780; aggregate
feedback bytes were 1,023,818 versus 1,428,340 (28.3% less). The raw retrieval
diagnostic packets are retained separately (14,234 bytes median): the model view
removes rank/debug excerpts and coalesces repeated publisher provenance while
preserving hydrated schema facts, inventory, truncation notices, and citation
identifiers. Some questions still exceed full-compact feedback size (p95 ratio
1.072). These are serialized bytes, not tokenizer counts or inference savings.

Local retrieval plus compact feedback construction took 1.82 ms median and 3.19 ms
p95, with per-database BM25 indexes reused and metadata/index setup reported
separately. Those are warm-index diagnostic timings, not end-to-end model latency.
The report pins data, selection, corpus, database, and source fingerprints. Earlier
full-packet snapshots remain preserved, and all 100 required/retrieved/missing/extra
table sets were verified identical after the serialization-only change.
Table coverage measures available schema information only, not SQL accuracy,
correct join/filter interpretation, or a guarantee of answer correctness.

## Local API

The existing explicit connection registry and browser consent are retained:

```sh
export NLQ_PROVIDER=ollama
export OLLAMA_MODEL=qwen3:8b
export NLQ_WORKFLOW=rag
export NLQ_GROUNDING=none
export RAG_RETRIEVAL_BACKEND=bm25
export RAG_RETRIEVAL_TOP_K=4
export RAG_RETRIEVAL_MAX_BYTES=24000
uv run bird-agent serve --config /absolute/path/connections.json
```

Hybrid additionally requires `RAG_RETRIEVAL_BACKEND=hybrid` and
`RAG_EMBEDDING_MODEL=YOUR_INSTALLED_EMBEDDING_MODEL`; unset that model for BM25.
API construction validates settings but does not create embedding services or
send text. The worker constructs the provider and performs retrieval only after
explicit submission consent. Questions, schema/catalog descriptions/examples,
evidence, and bounded row probes may then be sent to configured model providers.
History can contain questions, SQL, and result previews; keep the service local.
`/api/databases` reports modes and public retrieval settings, not server paths,
keys, or endpoint URLs.

Published API metadata requires both `NLQ_GROUNDING=published` and explicit
`BIRD_METADATA_ROOT`; every registered database must match its pinned snapshot.
Copied registries can retain old absolute paths, so verify their paths before
using another checkout. Retrieval environment settings outside RAG are rejected.

## MCP transport

The optional official MCP Python SDK is locked at 2.3.0. Install and launch this
project's local stdio server:

```sh
uv sync --extra mcp --locked
uv run --extra mcp bird-agent-mcp --config /absolute/path/connections.json
```

The client launches that command as a subprocess. There is no listening HTTP port,
remote authentication, automatic host registration, shell tool, or arbitrary-file
tool. Only operator-registered database IDs are accepted in tool requests; paths,
credentials, and metadata roots never come from model tool arguments. Configure
your chosen MCP host with that launch command and its absolute paths. Do not
publish this local server as a multi-tenant service without a separate security
and resource-isolation review.

Default tools are `list_databases`, `list_tables`, `describe_table`,
`retrieve_context`, and `validate_sql`, plus the `bird://databases` resource.
Every tool publishes typed input/output schemas and read-only annotations. For
row lookup and bounded query execution, the operator must additionally pass
`--allow-data-access`, which registers `lookup_values` and `execute_sql`. The
same SQLite statement allowlist, engine authorizer, disabled extensions,
deadlines, and preview caps apply. Metadata can contain original published
examples; disabling row-reading tools does not remove those catalog examples.

For exact original BIRD snapshots, explicitly add
`--grounding published --metadata-root /absolute/path/bird-mini-dev`. Wrong
database bytes or metadata hashes prevent startup. Hybrid MCP retrieval requires
all of `--retrieval-backend hybrid`, `--embedding-model YOUR_INSTALLED_MODEL`,
and `--allow-embedding-calls`; constructing the server does not make those calls.
Lexical retrieval never calls a model. Runtime tools are limited to two active
operations, a default 10-second deadline, and bounded output; the local index
cache holds at most eight database snapshots and rebuilds when metadata changes.

The built-in web/CLI agent uses the direct database adapter. MCP exposes the same
safe capabilities for external MCP hosts; it is an integration boundary, not a
separate accuracy algorithm. MCP clients remain responsible for presenting user
approval and treating returned catalog text/cells as untrusted data.

An actual stdio round-trip smoke test needs no model:

```sh
uv run --extra mcp python scripts/check_mcp.py \
  --config .data/bird-mini-dev/connections.json --database-id financial \
  --query "average salary by district" \
  --grounding published --metadata-root .data/bird-mini-dev
```

That command discovers tools, retrieves cited metadata, and compiles `SELECT 1`;
it never generates SQL answers or measures answer accuracy. Unit tests additionally
connect through the official in-memory SDK client and a real stdio subprocess,
test denied writes/attachments/filesystem functions, and check opt-in row access.

Protocol references: [official Python SDK](https://py.sdk.modelcontextprotocol.io/),
[structured outputs](https://py.sdk.modelcontextprotocol.io/servers/structured-output/),
and [stdio transport](https://py.sdk.modelcontextprotocol.io/run/).
