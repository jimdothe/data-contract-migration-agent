# Local BIRD benchmark protocol

This documents the historical paired protocol on **100 original questions**, not
all 500. The completed legacy comparison scored 8/100 single-pass and 12/100 agent;
the separately frozen Grounding V2 comparison scored 6/100 and 11/100. These are
public-development subsets, not official BIRD scores. See the
[V3 measurement report](../reports/bird-v3-measurement.md) for later experiments
and their distinct selections/settings. An integration smoke or a 100-question
subset must not be presented as the full 500-question result.

## Data and task boundary

Both strategies use the same frozen 100-question selection from the 500 original
SQLite questions in
[`birdsql/bird_mini_dev`](https://huggingface.co/datasets/birdsql/bird_mini_dev),
revision `5b256b5a9c17478f06ed6912612e9a14d17065c8` (2026 update / Mini-Dev 1024).
The [source lock](../benchmarks/bird-mini-dev.lock.json) pins annotations, database
artifacts, schemas and the upstream evaluator. Question wording, evidence,
difficulty, reference SQL and the 11 original databases are unchanged. The
project does not generate benchmark questions, source rows, migration labels,
dbt definitions, or reference answers.

The [100-ID manifest](../benchmarks/bird-qwen3-sample100.json) records a
database-proportional allocation across all 11 databases using Hamilton
largest-remainder sizing and deterministic SHA256 ranking with seed `42`.
Output IDs follow original publisher order; ties in allocation use database
names. All 11 integration-smoke IDs are excluded. The selection uses database
membership and question IDs, not question text, difficulty, reference SQL,
correctness labels, model predictions or a search for easy questions. This
creates an ID selection, not new dataset records, paraphrases, answers or source
rows. It is a reproducible public-data subset, not an externally held-out
benchmark.

The solver receives the question, permitted evidence and safe database tools.
Reference SQL is reserved for the evaluator. This is application-level input
isolation, not protection against arbitrary code execution by someone who owns
the local machine. BIRD Mini-Dev is public development data, not a private blind
test; hiding reference SQL from the solver does not make the dataset unseen.

## Runtime and frozen settings

The runner uses the locally installed Ollama service and `qwen3:8b`; it does not
use an OpenAI API key or call OpenAI for this experiment. The model is installed
separately, not bundled with the Python project. Run metadata records the verified
local model digest and provider settings. A loopback URL alone cannot prove a
custom local server is not forwarding requests: use the trusted Ollama service
and a locally installed model.

| Setting | Value for this comparison |
| --- | --- |
| Provider/model | Ollama / `qwen3:8b` |
| Context window (`num_ctx`) | 40,960 tokens |
| Sampling temperature / seed | `0` / `42` |
| Thinking mode | `false` |
| Maximum model turns per question | 10 |
| Maximum database tool calls | 64 |
| Per-question token budget | 60,000 reported input/output tokens |
| Per-question wall-clock budget | 180 seconds |
| Per-model-request deadline | 90 seconds, also bounded by remaining run time |
| Maximum generated output per request | 2,400 tokens |
| Query tool preview | 20 rows / 8,192 bytes |
| Separate schema-metadata budget | 65,536 bytes |

These are caps, not a promise that every question receives or consumes the whole
budget. Context length is distinct from cumulative input/output tokens across
multiple calls. A fixed seed and temperature do not guarantee byte-identical
outputs across runtime/hardware versions. Preserve model/runtime metadata,
software lockfile and solver-code fingerprint alongside the results.

`single_pass` receives the database schema, makes one structured SQL generation,
and executes it without a repair-generation loop. `agent` can discover schema,
inspect bounded values, execute candidate SQL and repair within the same run
caps. They share model/settings/questions and safety boundaries, but not the same
actual information exposure, number of requests or inference cost. The baseline
is this project's schema-grounded baseline, not a claim of reproducing the
publisher's prompt byte for byte.

## Reproduce the 100-question protocol in a fresh run

From the repository root, acquire/audit the pinned data and validate reference
queries first. Start Ollama separately if it is not already running, then:

```sh
ollama pull qwen3:8b
export OLLAMA_HOST=http://127.0.0.1:11434
uv run python scripts/run_local_bird_benchmark.py --allow-model-calls \
  --selection benchmarks/bird-qwen3-sample100.json \
  --output-dir .runs/qwen3-8b-sample100-new-run
```

The runner validates the manifest/revision and binds its SHA256 in run metadata
before model preflight. It supplies the identical selected IDs to `single_pass`
and `agent`, runs baseline first and agent second, then writes a paired
comparison. This protocol targets 100 questions per strategy. It does not create
a new dataset or silently choose only questions the model answered successfully.
On a Mac this can take hours or longer, depending on available memory, runtime,
model loading, contention and the number of repairs/timeouts. No fixed completion
time is promised. This is local inference, not GPU training; Kubernetes or a
dedicated GPU cluster is not required. CPU-only inference may be substantially
slower than an accelerated local runtime.

The command above writes to ignored local storage:

```text
.runs/qwen3-8b-sample100-new-run/
  single_pass.partial.json
  single_pass.json
  agent.partial.json
  agent.json
  comparison.json
```

Use `--output-dir /path/to/a/new-run` to preserve a distinct experiment. Do not
edit solver code, model settings, dataset bytes or budgets during a frozen run.
A changed configuration requires a new experiment rather than combining records
from different systems. Keep full prediction and failure traces locally; only
publish reports that are appropriate to redistribute and contain no secrets.

## Interruptions and checkpoints

Resume the same experiment with:

```sh
uv run python scripts/run_local_bird_benchmark.py --allow-model-calls --resume \
  --selection benchmarks/bird-qwen3-sample100.json \
  --output-dir .runs/qwen3-8b-sample100
```

Checkpoints are written atomically after saved outcomes and bound to the selected
IDs, dataset/database hashes, provider/model metadata, budgets and solver-code
fingerprint. Resumption rejects incompatible checkpoints instead of treating
their records as current results. Concurrent writers are not permitted.
A final report cannot be resumed without its original checkpoint, nor can an
existing comparison be resumed without both original strategy checkpoints.

Every saved outcome is retained, including failures and abstentions. They are
not retried to improve accuracy. A question interrupted before its outcome was
saved may run again; any model work done before that unsaved interruption can
therefore be repeated. This distinction matters when reporting elapsed compute
or number of requests across interrupted sessions. Never remove failed records
and present the remaining subset as a full run.

## Optional future 500-question run

The all-500 comparison is **manual and optional, not scheduled or running as a
follow-on commitment**. To request it later, omit `--selection` and choose a
separate output directory:

```sh
uv run python scripts/run_local_bird_benchmark.py --allow-model-calls \
  --output-dir .runs/qwen3-8b-full
```

That command would run 500 questions per strategy, including previously exposed
integration questions. A full run may take hours or longer. It must not be
silently substituted for the currently requested 100-question measurement.

## Scoring and measurement limits

The evaluator runs final predicted SQL and reference SQL against the same
unchanged database snapshot, then calls the pinned publisher's strict EX
comparison on complete results. It does **not** compare SQL text word for word,
and never scores a truncated tool/UI preview as a complete query result.

Strict EX compares result sets: row order and duplicate multiplicity are ignored,
and there is no floating-point tolerance. Different SQL can receive the same
score when its results match on the tested snapshot. A match is not proof of SQL
equivalence on all future inputs, correctness of an explanation, or fitness for
a customer's business process. Missing/rejected/failed/abstained predictions count
incorrect. Reference-execution or evaluator resource failures invalidate an
evaluation rather than silently shrinking its denominator.

The paired report preserves total question counts, per-question outcomes,
database/difficulty breakdowns, usage and operational metrics. Its descriptive
Wilson intervals summarize binomial proportions; they do not correct for shared
database structure, public-data exposure or guarantee customer performance.
This is a local EX-compatible measurement, not an official BIRD submission or a
blind-test score. Do not compare it with the legacy migration classification
percentage.

The paired runner executes baseline first and agent second. Workflows are not
randomized or cache-controlled. Model loads, warm caches, background activity and
thermal conditions can differ; wall-clock latency includes local-service
overhead and any model loads within the timed workflow. Do not attribute a
latency difference solely to the agent algorithm or extrapolate a warm smoke
runtime to a cold larger run without measurement.

## Debugging exposure and retained integration artifacts

The following original question IDs are selected for the v2 integration smoke:

```text
0, 49, 118, 149, 163, 194, 240, 295, 332, 382, 468
```

IDs `0` and `118` were inspected during integration debugging. Conservatively
also treat `49` and `149` as debugging-exposed because they may have been touched
while diagnosing schema/budget failures. All 11 IDs above are conservatively
treated as exposed and excluded from the primary 100-question manifest. This
separation does not turn public development data into a blind test. Any optional
future 500-question run would include these exposed questions and must not be
described as entirely unseen or as an independent holdout. No private test split
has been created here.

The v2 single-pass integration smoke completed with **2/11 strict-EX matches**;
that is an integration-subset result, not the 100- or 500-question score. The
agent smoke was deliberately stopped when the requested next experiment changed
to 100 questions. It saved four outcomes: IDs `0`, `49` and `118` completed SQL
execution, while `149` abstained. Execution completion does not itself establish
correctness. ID `163` was in flight when interrupted and has no saved outcome.
There is no completed 11-question agent score and no valid paired comparison
between those four saved agent outcomes and the 11-question baseline.

The interrupted unsaved attempt still consumed local time/model work. Its work
is not recoverable from the saved-outcome token/latency totals, so those totals
must not be presented as the entire cost of all debugging and interrupted
sessions. The 100-question experiment is separate; it does not recycle these
partial smoke outcomes into its denominator.

Earlier local integration artifacts are preserved under ignored `.runs/`:

- `.runs/qwen3-8b-smoke-single-pass.partial.json`: v1 partial run with broken
  integration. It is excluded from accuracy claims because the integration was
  not valid, not because its answers were inconvenient. Do not combine its
  records with the v2 run or quietly present it as a measured baseline.
- `.runs/qwen3-protocol-smoke-v2.json`: repeated question-0 protocol check. This
  validates integration behavior on an exposed question, not general accuracy.
- `.runs/qwen3-8b-smoke-v2-agent.partial.json`: the four saved agent outcomes and
  their configuration. Preserve the partial state; do not invent a fifth result,
  claim all 11 finished, or score it against the larger baseline denominator.

These local files are not shipped with a fresh clone. Preserve them when auditing
the original experiment. Report the 100-question paired outcomes only after both
strategies and scoring actually finish. No predicted 100-question accuracy is
supplied by this document.
