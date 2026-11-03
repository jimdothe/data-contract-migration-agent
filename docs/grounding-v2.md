# Grounding V2: explicit, separately measured workflows

This guide describes the grounded workflow added separately from the original
legacy experiment. Both original 100-question experiments are now complete:
legacy scored 8/100 single-pass and 12/100 agent; Grounding V2 scored 6/100 and
11/100. V2 did not improve those scores. See the
[latest measurement report](../reports/bird-v3-measurement.md) for V3's different
protocol and selections. This project does not generate questions, SQL labels,
database rows or dbt metadata. Offline tests do not establish answer accuracy.

## What changes

- `--workflow legacy` preserves the previous solver. `--workflow grounded` selects
  a shared-schema, typed-plan, bounded check/repair workflow. Plan and SQL checks
  validate observable structure; they do not prove business correctness.
- `--grounding none` uses native SQLite metadata only. `--grounding published`
  explicitly loads checksum-pinned BIRD schema descriptions and examples from
  `baseline_inference/schemas/sqlite.json`. That loader never reads questions,
  reference SQL, or execution labels.
- In the grounded workflow, single-pass and agent runs receive the same published
  catalog facts when that option is selected. Publisher relationship hints are distinct from actual
  database-enforced foreign keys. Examples are not exhaustive value inventories.
- Grounded native providers request typed plans. Local defaults remain
  temperature zero and thinking disabled; optional sampling changes must be
  measured separately, not treated as established improvements.

## Explicit benchmark configuration

Keep the publisher cache separate and use a fresh output path. These are usage
examples, not commands automatically executed by the project:

```sh
export BIRD_DATA_ROOT="/absolute/path/to/existing/bird-mini-dev"
uv run bird-agent benchmark \
  --root "$BIRD_DATA_ROOT" \
  --provider ollama --model qwen3:8b \
  --workflow grounded --grounding published \
  --strategy single_pass --question-id 0 \
  --output .runs/grounded-v2-smoke/single_pass.json \
  --allow-model-calls
```

For the paired frozen selection, use the same mode flags for both strategies:

```sh
uv run python scripts/run_local_bird_benchmark.py \
  --root "$BIRD_DATA_ROOT" \
  --selection benchmarks/bird-qwen3-sample100.json \
  --workflow grounded --grounding published \
  --output-dir .runs/grounded-v2-sample100 \
  --allow-model-calls
```

Do not reuse a legacy checkpoint for V2. Checkpoints bind workflow, metadata mode,
per-database catalog revision/hash, model/provider settings, budget, selected IDs,
database hashes, code/dependency/runtime fingerprints, and extension code. Resume
with the same options and `--resume`; stored failures and abstentions are retained.

The smoke example uses a previously exposed debug ID excluded from the frozen
100-question selection. The paired runner applies identical grounding facts and
run caps to both strategies; their exploration, repair, and actual inference costs
can differ. Its comparison report records those limitations.

On `bird-agent benchmark` and `bird-agent query`, `--think`, `--temperature`,
`--top-p`, and `--top-k` are optional local-provider controls. They remain
off/unspecified unless requested. Unsupported hosted-model controls are rejected
rather than silently ignored. These flags are not options of the paired script.

## A standalone database query

Generic customer SQLite databases require no BIRD metadata:

```sh
uv run bird-agent query --database /absolute/path/customer.sqlite \
  --question "A customer-provided business question" \
  --provider ollama --model qwen3:8b --workflow grounded --allow-model-calls
```

For an actual BIRD database, supplying published metadata additionally requires
`--grounding published --metadata-root "$BIRD_DATA_ROOT" --database-id <BIRD ID>`.
The database bytes must match that publisher snapshot's pinned SHA-256; a matching
database ID or schema is insufficient. Exact copies at other paths are supported.
Unrelated or modified customer databases are rejected from published grounding.

## Local web API

The existing connection registry remains a list of explicitly registered SQLite
paths. No database or metadata paths are accepted from a query request.

```sh
export NLQ_PROVIDER=ollama
export OLLAMA_MODEL=qwen3:8b
export NLQ_WORKFLOW=grounded
export NLQ_GROUNDING=published
export BIRD_METADATA_ROOT="$BIRD_DATA_ROOT"
uv run bird-agent serve --config /absolute/path/bird-connections.json
```

For a generic customer database, use `NLQ_GROUNDING=none` and leave
`BIRD_METADATA_ROOT` unset. Setting `BIRD_METADATA_ROOT` alone does not enable metadata.
Published mode verifies every registered database against its exact pinned BIRD
snapshot before attaching publisher semantics; unrelated files fail registration.
If copying a cache to another checkout, regenerate its connection registry: copied
registries may still contain absolute paths to the previous checkout's databases.
The API reports active modes and catalog provenance without exposing server paths.
Model calls still require explicit request consent; local execution history can
contain questions, SQL, and bounded result previews.

## Verification and claims

Offline tests use software fixtures and unchanged publisher artifacts. They verify
wiring, safety, provenance, and plan/check behavior—not model accuracy. Existing
reference SQL remains evaluator-side. Strict EX compares full result-row sets,
not SQL spelling, and intentionally ignores row order and duplicate multiplicity.
Execution or plan validation alone must never be presented as a verified answer.
See the [offline verification record](../reports/bird-grounding-v2-verification.md).

The offline capacity regression runs both strategies through their actual first
prompt construction for all eleven publisher catalogs, using a short software
fixture question and no model transport or annotation reads. It checks the
provider's conservative input estimate plus 2,400 output tokens against the
40,960 context setting, including runtime-budget instructions. It does not measure
actual model tokenization or guarantee that arbitrary questions or later turns fit.

Before claiming improvement, complete the frozen comparison, retain failures,
report the selected denominator and budgets, and separate successful SQL execution
from correct answers. Local Ollama has no paid API fee; hardware and runtime costs
are not measured.

V2 was informed by error analysis of the existing 100-question selection. A rerun
on that selection is a development-set engineering comparison, not an unseen
holdout result. Use a separately frozen selection of original, previously uninspected
questions before making a generalization claim; do not synthesize new labels.
