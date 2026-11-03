# Qwen3:8B V3 measurement

Measurement date: 2026-11-02. Status: all model calls stopped before the cutoff;
independent audits complete. Some planned arms remain partial or unstarted.

Only the installed local `qwen3:8b` model is used. No model download, hosted API,
training, synthetic benchmark question, or changed reference label is involved.
The shared authorization is about two hours, ending **23:52 UTC**; a new stage
does not reset that allowance. Earlier legacy and Grounding V2 runs are preserved.

## 1. Protocol and thinking pilot

The frozen 12 original question IDs are
`4,50,136,153,171,212,277,301,340,397,443,475`, covering all 11 databases.
They were selected using ID/database metadata only from the already exposed
100-question development selection. This is **not an unseen holdout**.

Every arm is single-pass with published metadata grounding, the same upfront
context, temperature 0, seed 42, context 40,960, 60,000 total tokens, 2,400 output
tokens, 180 seconds overall, 90 seconds per request, 64 tool calls, one turn and
zero repairs. Thinking consumes the same output cap. SQL-only plans are derived
from the generated SQL AST for adapter compatibility, not independently inferred
user intent.

| Profile | Correct / selected | Strict EX | Completed / failed / abstained | Median / P95 seconds | Input / output tokens |
| --- | --- | --- | --- | --- | --- |
| SQL-only, thinking off | 2/12 | 16.7% | 10 / 2 / 0 | 16.12 / 33.21 | 55,735 / 1,031 |
| SQL-only, thinking on | 7/12 | 58.3% | 10 / 2 / 0 | 53.72 / 88.99 | 55,664 / 19,571 |
| Decision JSON, thinking off | 2/12 | 16.7% | 9 / 3 / 0 | 23.96 / 42.45 | 58,221 / 4,879 |
| Decision JSON, thinking on | **Unscored: 2 saved of 12** | — | 1 / 1 / 0 saved | Partial only | At least 5,040 / 1,334 |

The last arm stopped at question 50 after its 90-second request deadline without
returned usage (`USAGE_UNAVAILABLE`). It was not retried or assigned an accuracy.
Ollama's local log confirmed cancellation and an idle inference slot. The first
three completed arms have complete reported usage; the combined pilot's 174,660
input and 26,815 output tokens are **lower bounds** because of the unknown call.
Local API fees exclude hardware, electricity and runtime; no dollar saving is
inferred from tokens.

SQL-only thinking on versus off: two both-correct, five thinking-only correct,
zero off-only correct, five both-wrong: **+5/12, or +41.7 percentage points** on
these same development questions. That is an exploratory small-sample result,
not a full BIRD score or proof of generalization. It motivates the next explicit
SQL-only/thinking-on experiment; it does not silently change product defaults.

The [independent protocol release audit](bird-v3-protocol-release-audit.json) checks exact IDs,
frozen source/dependency/runtime fingerprints, model identity/settings, original
database and catalog hashes, complete checkpoint/final agreement, and per-run
usage. It independently re-executes all 36 completed-arm predictions and confirms
every saved correctness/status label. It contains identifiers and aggregate
evidence, not copied benchmark questions or reference SQL.

## 2. Shared-budget workflow ablation

The first attempt stopped with six saved control outcomes after question 212 hit
a request timeout with unknown usage. It has no complete arm and no accuracy or
paired comparison. Its [stopped-attempt release audit](bird-v3-workflow-stopped-release-audit.json)
is retained; outcomes are not overwritten or silently retried.

A fresh, explicitly versioned measurement policy kept a timed-out question
failed and continued to the next question. This is appropriate for the user's
local runtime limit: answer-quality EX can remain complete while token usage is
an explicit lower bound. Identity/source/data integrity failures remain fatal.
The per-question workflow still fails closed, never accepting SQL from an
unknown-usage request. This policy is recorded before calls and applied to every
arm, not chosen after seeing which questions are correct.

The [independent workflow audit](bird-v3-workflow-final-audit.json) confirms the
following results on the same exposed 12. All profiles use SQL-only output,
thinking on, published grounding, and the same overall per-question caps:
180 seconds, 90 seconds/request, 60,000 tokens, 2,400 output tokens, 64 tool calls,
10 turns, and two repairs. Three candidates would divide that budget, not receive
three times the compute.

| Agent profile | Correct / selected | Strict EX | Completed / failed / abstained | Median / P95 seconds | Known input / output tokens |
| --- | --- | --- | --- | --- | --- |
| Grounded control | 6/12 | 50.0% | 9 / 3 / 0 | 54.16 / 90.02 | 48,641 / 17,629 |
| Verified, full context, one candidate | 4/12 | 33.3% | 8 / 4 / 0 | 80.97 / 137.64 | 56,771 / 13,182 |
| Verified, BM25, one candidate | **Unscored: 9 saved of 12** | — | 3 / 6 / 0 saved | Partial only | At least 9,481 / 3,140 |
| Verified, full context, three candidates | **Not started** | — | — | — | — |

Control has one unknown-usage call, verified/full four, and the RAG prefix six;
all token totals above are lower bounds. Every unknown-usage question remains a
failed/no-SQL prediction and counts wrong in a completed strict-EX denominator.
The verified profile includes an additional generation hint, checks and probes;
this is a whole-pipeline comparison, not an isolated causal test of checker logic.

Paired verified/full minus control: four both-correct, zero verified-only,
two control-only, six both-wrong: **-2/12, or -16.7 percentage points**. The added
profile did not beat the simpler control on this small development selection.
Neither profile is an official or generalizable accuracy estimate.

After a power-interruption timing gap, the workflow stage was operator-stopped to
reserve the remaining authorized time for holdout: only its validated worker was
terminated at 23:24:57 UTC and the parent saved its summary and exited with code 2
by 23:24:59. Its nine
saved RAG outcomes are preserved; an interrupted unsaved attempt may have consumed
additional unreported tokens. See [operator-stop evidence](bird-v3-workflow-operator-stop.json).
No RAG accuracy, three-candidate score or oracle-at-three is claimed. macOS power
logs subsequently confirmed low-power hibernation from 22:59:07 to 23:14:48 UTC
(941 seconds). The original deadline was not extended. This explains the missing
wall-clock time, not every timeout; sequential latency remains confounded.

The [pre-frozen selection policy](../benchmarks/bird-v3-selection-policy.json)
considers complete audited arms only. Its
[recorded decision](bird-v3-profile-selection.json), frozen at 23:25:55 UTC before
holdout preparation, chose **grounded control / SQL-only / thinking on**. RAG,
semantic review and candidate pooling remain opt-in, not presumed improvements.

## 3. Disjoint project holdout

The [24-question parent manifest](../benchmarks/bird-qwen3-holdout24.json) excludes
the original development 100, 11 explicit debug questions, and recorded prior
project model-inference exposure. Selection uses only original ID/database
metadata. A deterministic nested 12-question option preserves all 11 databases
when the remaining runtime cannot support the parent 24. The exact evaluated
denominator and chosen configuration must be frozen before any holdout call.
The nested 12 are `7,62,71,144,162,183,215,281,322,375,392,496`, covering all
11 databases. The chosen grounded control is compared with a grounded single-pass
baseline using the same model, protocol, thinking and configured caps; realized
turns, probes and cost may differ. Inference began at 23:26:25 UTC, still bounded
by the original 23:52 UTC cutoff. It stopped at 23:48:51 UTC after preserving
12/12 baseline outcomes and 4/12 agent outcomes. The frozen runner reserves 195
seconds for a full next question and stopped before that reserve would no longer
fit; it did not squeeze in another request or extend the deadline. Exit code 2
records the expected incomplete/deadline result, not a normal all-arms-complete
exit. At 23:48:59 UTC, listener-only TCP state and Ollama cancellation/idle logs
confirmed no active inference. No partial-agent accuracy or paired score is
reported. The [create-only stop record](bird-v3-holdout-stop.json) binds the
selection decision, audit, terminal result and daemon-idle evidence. The other
12 parent questions remain unused.

The [independent final holdout audit](bird-v3-holdout-final-audit.json) verifies
the frozen selection/exclusions, source/runtime/model configuration, unchanged
database/catalog hashes, checkpoints and final reports, and independently
re-executes the completed baseline predictions. Its SHA256 is
`7f923c8144e26219839c49f94898ae7682891733e750a5b6d0a34fab2f5d68b6`.

| Holdout strategy | Correct / selected | Strict EX | Executed / failed / abstained | Median / P95 seconds | Known input / output tokens |
| --- | --- | --- | --- | --- | --- |
| Single-pass | 0/12 | 0.0% | 2 / 10 / 0 | 90.01 / 90.03 | At least 8,514 / 1,088 |
| Grounded agent | **Unscored: 4 saved of 12** | — | 1 / 3 / 0 saved | 90.02 / 90.02, partial only | At least 4,880 / 827 |

The baseline's two successfully executed SQL predictions both failed result-set
comparison; its other ten questions failed with `USAGE_UNAVAILABLE` after the
request deadline and remain missing predictions. The agent's saved prefix has
three such failures. There is no agent correctness denominator or paired accuracy
difference. Combined recorded input/output is at least **13,394 / 1,915 tokens**;
13 calls have unknown usage. Strict quality coverage for the baseline is complete,
but resource accounting is not. The agent's remaining eight selected questions
were not completed; do not count them as an evaluated smaller suite or silently
fill them from another experiment.

No saved holdout outcome has an `OUTPUT_TRUNCATED` error. Unknown failed responses
cannot establish whether the daemon would eventually have exceeded its output
cap; do not infer that truncation was impossible.

This is a poor constrained-pipeline result, dominated by request failures, not
evidence of a generalization gain or state-of-the-art capability. The hardware
and timing observations below are confounders, not a proven diagnosis for each
timeout. No additional model experiments were started after the stop.

This is a **public-development, project-history-disjoint** holdout, not an
externally blind evaluation. Model-pretraining contamination is unknown. Do not
tune on holdout outcomes and then keep describing them as unseen evidence.

## Earlier results are different experiments

| Checkout / suite | Single-pass | Agent |
| --- | --- | --- |
| Legacy, original exposed 100 | 8/100 (8%) | 12/100 (12%) |
| Grounding V2, same exposed 100 | 6/100 (6%) | 11/100 (11%) |

The new 12-question protocol percentages cannot be subtracted from these
100-question percentages to claim an improvement. Protocols, code, budgets and
selected populations must be matched for attribution.

## What correctness and safety mean

Correctness uses the pinned publisher's strict-EX comparator over **complete query
result sets**, not identical SQL text or capped UI previews. Its semantics ignore
row ordering and duplicate multiplicity, and one database snapshot cannot prove
general SQL equivalence or an unquestionable business interpretation. Reference
SQL stays evaluator-side; generation, retrieval and candidate selection never
receive it.

The [semantic compatibility audit](bird-semantic-compatibility-final-audit.json)
finds substantive supported rules on only 10/100 reference queries. It reports no
reference contradictions, but one validly compiling set-operation query remains
unsupported by the checker. Most wrong V2 answers are not blocked. A clean review,
successful SQL execution or candidate agreement does not certify an answer.
Differently cased literal matches remain advisory because implicit SQLite
collations may accept them. The UI labels execution unverified and provides a
manual clarification/retry path with renewed consent.

The [research notes](../docs/research-notes.md) distinguish paper-inspired ideas
from systems not reproduced here. Software tests establish implementation
behavior, not model accuracy. Sequential non-cache-controlled runs also confound
latency with loading, caching and thermal effects.

A [read-only resource observation](bird-v3-environment-observation.json) at
23:33:40 UTC found an Apple M4 Pro with 24 GiB RAM and approximately 10.4 GiB of
system-wide swap in use. It was on AC power with a 7% charging battery. A separate
power-log check confirmed the 941-second low-power hibernation described above.
Swap use may contribute to variable latency, but does not identify a paged process
or establish the cause of individual timeouts. No apps, hardware settings or model settings
were changed in response. These scores measure this local pipeline under its
caps, not unconstrained model capability or controlled hardware speed.

Latency tables use the saved per-run monotonic-clock durations, not end-to-end
UTC elapsed time. They must not be used to reconstruct the full session duration
across system hibernation, setup, audits and interrupted unsaved work.

Experiments execute immutable source snapshots. A later development-only
structured-Decision provider hardening patch makes response identity/thinking
violations sticky and fatal. It is covered by software tests but was not exercised
by these SQL-only model measurements; do not substitute the final working-tree
hash for a report's frozen source hash.

The [measured-source archive index](source-snapshots/index.json) preserves the
actual source files used by every experiment, not just their hashes. Archives
exclude datasets, reference records, databases, weights, credentials and logs.
The [software verification](bird-v3-software-verification.json) records 1,212
passing tests, one unconfigured live PostgreSQL skip, lint/JavaScript checks,
and a byte-verified wheel. The [real UI smoke test](bird-v3-ui-smoke.json)
records local Qwen execution and consent-clearing manual clarification on an
exposed development question; it is not an additional accuracy measurement.

## Local handoff

The loopback demo at <http://127.0.0.1:8862> was restarted with the final software
and the preselected grounded / published / SQL-only / thinking-on profile, with
a 90-second request deadline. The browser and API showed 11 registered databases,
no setup error, blank question input, unchecked consent and a disabled Run button.
The one earlier completed smoke run remains in history. Restart/configuration
verification did not submit another model query; endpoint availability is checked
only when a user consents to a new run. Product defaults were not changed.

This is a local, uncommitted/unpublished SQLite v1 handoff. No remote deployment,
PostgreSQL analytics support or production-readiness claim is made.
