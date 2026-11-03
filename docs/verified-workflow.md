# Opt-in semantic evidence review

`--workflow verified` adds bounded candidate generation, evidence checks, and
candidate selection to the existing read-only SQL agent. The name describes the
workflow; it does **not** mean its answers are verified correct. Existing legacy,
grounded, and RAG defaults remain unchanged. No accuracy improvement is established
by wiring tests, successful execution, candidate agreement, or a clean review.

## Explicit configuration

| Option | Default | Accepted values |
| --- | --- | --- |
| `--candidate-count` | `1` | `1`, `3` |
| `--context-mode` | `full` | `full`, `rag` |
| `--semantic-policy` | `enforce` | `audit`, `enforce` |
| `--value-probe-limit` | `2` | Integers `0..4` |

These flags are rejected outside the verified workflow rather than silently
ignored. Full context is the initial experimental configuration; it requires no
embedding service. For RAG context, explicitly choose `--context-mode rag`; only
then are the existing retrieval/embedding options accepted. See the [RAG guide](rag-mcp.md)
for those settings and the separate retrieval diagnostic.

All candidates share one run budget: selecting three does not multiply the token,
tool, or deadline caps by three. Candidate agreement is evidence for selection,
not proof that they interpreted the request correctly. Enforcement may abstain
when the available evidence is insufficient or a blocking issue is found; an
abstention requests review rather than asserting the question has no answer.
Audit mode records findings for inspection and must not be treated as an approval
to rely on a result.

## Standalone query

These are opt-in usage examples, not commands executed during implementation:

```sh
uv run bird-agent query \
  --database /absolute/path/customer.sqlite \
  --question "A customer-provided business question" \
  --provider ollama --model qwen3:8b \
  --workflow verified --context-mode full --candidate-count 1 \
  --semantic-policy enforce --value-probe-limit 2 \
  --allow-model-calls
```

For a separately measured three-candidate experiment, change `--candidate-count`
to `3` and retain the same total run caps. Use a real user-provided question;
never paste benchmark reference SQL into question/evidence fields. Generic
customer SQLite files use native metadata. Published BIRD grounding remains an
explicit option, permitted only for the exact pinned original database bytes.

## Benchmark integration

The direct benchmark command below supports the default `--response-mode decision`.
It explicitly rejects SQL-only mode; protocol/thinking and SQL-only benchmark
profiles use `scripts/run_sql_experiments.py` or `scripts/run_verified_experiments.py`,
which bind their adapter and model identity in experiment metadata. Consult their
`--help` and use fresh outputs; do not silently substitute one protocol for another.

```sh
uv run bird-agent benchmark \
  --root /absolute/path/to/existing/bird-mini-dev \
  --provider ollama --model qwen3:8b \
  --workflow verified --context-mode full --candidate-count 3 \
  --semantic-policy enforce --value-probe-limit 2 \
  --strategy agent --question-id 0 \
  --max-tokens 60000 --max-seconds 180 --max-request-seconds 90 \
  --output .runs/verified-development-smoke/agent.json \
  --allow-model-calls
```

Use a fresh output/checkpoint for every changed experiment; do not overwrite
legacy, grounded, or RAG reports. The example uses a previously exposed debug ID,
not unseen evidence of quality. Benchmark reference SQL and evaluator labels must
remain outside all candidate prompts, tools, and runtime selection decisions.
Report selected-answer EX separately from evaluator-only oracle-at-k, abstention,
coverage, failures, latency, and known/unknown usage. Oracle-at-k is a diagnostic
upper bound, not a selector available to the product.

The evaluator separates the **feasible oracle** (safe, eligible candidates from a
globally valid pool) from the **generated-executable oracle** (safe saved SQL,
including blocked or invalid-pool candidates). Unknown usage or a model identity
failure invalidates the whole question's pool; an earlier candidate cannot become
a deployed answer through the oracle diagnostic. Truncated previews never count
as result agreement, repeated SQL does not create independent votes, and generic
advisory counts are not calibrated risk scores.

### Wall-bounded local experiment policy

History locations are explicit and portable: `scripts/prepare_bird_holdout.py`
requires `--checkout /absolute/path/to/checkout`, repeated for **every** relevant
project checkout. `scripts/run_bird_holdout.py` requires the corresponding
repeatable `--history-checkout` argument, including with `--prepare-only`.
Neither script discovers personal-machine paths or assumes that one checkout
contains the complete exposure history. Missing arguments fail before metadata
inspection, history auditing, output creation or model contact. Existing selection
manifests and measured outcomes remain frozen; this does not authorize a new run
or regenerate a holdout.

The frozen holdout manifest pins its original preparation-script SHA256 as well
as its development-selection hash. Historical audits require that matching
original source snapshot and the recorded history artifacts. The current release
intentionally rejects the old manifest when its pinned preparer differs from the
portable script; do not change manifest hashes or bypass provenance checks to
make it pass.

The experiment runners freeze source, selected IDs, local model identity,
settings, and checkpoints before calls. Use a fresh output directory for a
changed experiment. The verified and project-holdout runners require an absolute
UTC `--deadline-utc`; all stages of one authorization must share that deadline,
not receive a new allowance each time. The
[measurement report](../reports/bird-v3-measurement.md) records the actual scope.

By default, unknown usage stops a suite. The explicit local-only
`--continue-on-unknown-usage` policy instead keeps that question **failed**, with
no accepted SQL/execution, and proceeds to the next original question. It does
not retry the failed question or expand its budget. Complete quality EX can then
coexist with incomplete usage accounting: token totals must be labeled lower
bounds. Identity, source, or data failures remain fatal in either policy. A partial
arm has no accuracy, and only complete audited arms may enter paired comparison
or development-profile selection.

Use `scripts/audit_sql_experiment.py --help` for independent offline re-scoring
and `scripts/compare_verified_candidates.py --help` for evaluator-only pool
diagnostics. Both publish new outputs without replacing original reports. The
frozen [development selection policy](../benchmarks/bird-v3-selection-policy.json)
chooses a whole pipeline before project-holdout inference; it never chooses SQL
per question using evaluator answers.

## Local web application

The server controls workflow settings; clients cannot replace them in a query
body. The browser displays active configuration, assumptions, semantic issues,
candidate summaries, and check/selection evidence using text-only rendering.

```sh
export NLQ_PROVIDER=ollama
export OLLAMA_MODEL=qwen3:8b
export NLQ_WORKFLOW=verified
export VERIFIED_CANDIDATE_COUNT=1
export VERIFIED_CONTEXT_MODE=full
export VERIFIED_SEMANTIC_POLICY=enforce
export VERIFIED_VALUE_PROBE_LIMIT=2
uv run bird-agent serve --config /absolute/path/connections.json
```

For RAG context set `VERIFIED_CONTEXT_MODE=rag`; optional `RAG_*` settings retain
their existing meaning. RAG settings with full verified context, or `VERIFIED_*`
settings under another workflow, fail configuration. Construction validates
settings without model calls. A submission still requires explicit consent
before questions, evidence, schema/catalog facts, or selected values reach a model
provider. Hosted providers may incur fees; all models and endpoints stay server-side.

The UI labels successful SQL as **Executed · unverified**, and an abstention with
semantic review as **Needs review · abstained**. No clean finding or selected
candidate is labeled business-correct. Local history/export retains result
assumptions and semantic-review evidence for inspection; use approved data only.

For an abstention or review-required result, **Clarify and retry** restores the
original question/evidence, opens business context, focuses the context field,
and clears consent. Read the displayed abstention explanation, add your own missing
definition or clarification, then explicitly consent and submit a new run. The
button never submits automatically or asserts that a clarification fixes the
answer; the earlier run stays in history. If its database is no longer registered,
the database selection is cleared and must be chosen explicitly. This is a manual customer clarification
loop, not measured BIRD-INTERACT performance or a generated benchmark interaction.

The current exposed 100-question development selection has informed engineering
decisions. Future reruns on it are development comparisons, not blind tests or
generalization claims. Keep the existing measurements frozen and evaluate this
workflow independently before changing the product default.

## Local response profiles

CLI queries accept `--response-mode decision|sql_only`, `--think`, and
`--max-request-seconds` in `(0,90]` (default 45). SQL-only requires the local
Ollama provider and a grounded, RAG, or verified workflow; legacy and hosted
OpenAI SQL-only requests are rejected. The adapter derives a structural plan
from the untrusted SQL AST, not independently inferred user intent. Existing
read-only execution and semantic checks remain in force.

SQL-only generation returns final SQL, not model-requested inspection/retrieval
actions. Automatic upfront grounding, verifier value probes, compilation and
bounded repair still run. Use Decision mode for model-directed tool actions.
Accordingly, a SQL-only RAG score measures the selected metadata context and
pipeline, not adaptive retrieval or MCP transport. The MCP server is a separately
tested integration boundary; the built-in application calls the direct adapter.

```sh
uv run bird-agent query \
  --database /absolute/path/customer.sqlite \
  --question "A customer-provided business question" \
  --provider ollama --model qwen3:8b --workflow verified \
  --response-mode sql_only --think --max-request-seconds 90 \
  --allow-model-calls
```

Equivalent server-side settings for that explicit local response profile are:

```sh
export NLQ_PROVIDER=ollama
export NLQ_WORKFLOW=verified
export NLQ_RESPONSE_MODE=sql_only
export OLLAMA_THINK=true
export NLQ_MAX_REQUEST_SECONDS=90
```

The server accepts only `true`/`false` for thinking and a finite positive request
deadline no greater than 90. Defaults remain Decision mode, thinking off, and 45
seconds; changing them is not automatic. The installed model must advertise
thinking capability. Endpoint configuration and model/adapter construction make
no inference calls; consent is still required. Active settings are reported in
the UI and exported result metrics without endpoint URLs or keys. Do not claim
these settings match a measured profile unless protocol, model/digest, thinking,
context, budgets, deadline, and other settings actually match its frozen record.
