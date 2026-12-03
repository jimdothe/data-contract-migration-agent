# Local LLM evaluation: constrained output and evidence retrieval

Date: December 3, 2026. Suite: all 320 project-authored migration cases
(`--catalog-split all`). Models: `qwen3:8b` (digest `500a1f067a9f…`) and
`llama3.1:8b` (digest `46e0c10c039e…`) on Ollama 0.40.19, temperature 0, seed 42,
thinking off, one run per configuration on an Apple Silicon Mac with 24 GB memory.

## What the LLM does here

Risk labels come from the deterministic rules engine in every strategy. The model
writes each finding's explanation and selects the source lines that support it.
These runs therefore measure **output reliability and evidence grounding**, not
independent risk-classification accuracy. The application success rate is shown
only to make fail-closed cases visible; in grounded mode it equals the rules
engine's 90.3% by construction.

## 1. Baseline: free-form structured actions (`workflow`)

The existing workflow collected evidence deterministically, then let the model
choose further inspection actions before finishing. Its output schema allowed any
model name or citation string, and retrieval was capped at 10,000 characters.

| Measure | qwen3:8b | llama3.1:8b |
|---|---:|---:|
| Cases completed / failed closed | 202 / 118 | 167 / 153 |
| First answer passed every check | 53.8% | 45.0% |
| Cases with an invented model or citation ID | 11.2% | 1.2% |
| Malformed output events | 85 | 25 |
| Evidence did not fit the 10,000-character cap | 32 | 32 |
| Context or output limit reached during extra turns | 0 | 72 |
| Median input tokens, completed cases | 2,474 | 13,054 |

Every failure was caught by validation and failed closed, so no unverified
assessment reached a user. The cost was that 37–48% of cases produced nothing.

## 2. Change: grounded mode (`--strategy grounded`)

- One model call per case after deterministic evidence collection, with no
  free-form tool loop, so the context cannot grow between turns.
- A case-specific JSON schema, enforced by Ollama's constrained decoding,
  requires every registered model exactly once and limits `evidence_ids` to the
  citation IDs present in the retrieved evidence.
- The retrieval budget is derived from the model's context window (32,768 tokens,
  byte-per-token reservation) instead of a fixed 10,000-character cap.
- Server-side validation is unchanged: citations, scope, dependency paths and
  mechanical labels are still checked, with one bounded repair before failing closed.

| Measure | qwen3:8b before | qwen3:8b after | llama3.1:8b before | llama3.1:8b after |
|---|---:|---:|---:|---:|
| Cases completed | 202 | **320** | 167 | **320** |
| First answer passed every check | 53.8% | **100%** | 45.0% | **100%** |
| Invented model or citation ID | 11.2% | 0% | 1.2% | 0% |
| Cited a line naming the changed column, when the SQL names it | 98.3% | 100% | 97.5% | 97.5% |
| Explanation calls the column unused although rules found a dependency (upper bound) | 0.3% | 0.8% | 0.0% | 1.6% |
| Median latency, all cases (s) | 17.4 | 12.7 | 20.3 | 11.8 |
| Median input tokens, completed | 2,474 | 2,050 | 13,054 | 1,817 |

The "unused" check flags explanations that say the changed column is not used
while the rules engine's reason does not establish independence. Manual review
of flagged examples found that many are not errors. Some models use a same-named
column from another table. Others get a NOT NULL tightening judged compatible,
for which the rules reason doesn't say whether the column is consumed. Treat the
figure as an upper bound. The before-runs only completed the easier cases, so the
small increase isn't a like-for-like regression.

## 3. Retrieval comparison: retrieved lines vs full SQL (grounded mode)

Same models and settings, changing only `--evidence-mode`. Full mode sends every
nonblank line of every registered model.

| Measure | qwen3:8b retrieved | qwen3:8b full | llama3.1:8b retrieved | llama3.1:8b full |
|---|---:|---:|---:|---:|
| Cases that fit the 32K context | 320 | 290 | 320 | 290 |

On the 290 cases both modes completed:

| Measure | qwen3:8b retrieved | qwen3:8b full | llama3.1:8b retrieved | llama3.1:8b full |
|---|---:|---:|---:|---:|
| Cited a line naming the changed column, when the SQL names it | **100%** | 75.9% | **97.3%** | 67.1% |
| Citation overlaps the rules engine (non-compatible findings) | 87.8% | 78.3% | 92.6% | 80.4% |
| Median input tokens | 1,903 | 2,642 | 1,697 | 2,424 |
| Median latency (s) | 11.1 | 17.4 | 9.8 | 14.3 |

Lineage-guided retrieval kept every case within the context window, cut median
input tokens by 28–30% and latency by 31–36%, and raised the share of citations
that point at a line using the changed column by 24–30 percentage points.

## Limits

- The suite is project-authored; the cases are not independent production changes.
- One run per configuration at temperature 0; no variance estimate.
- Citation relevance and the "unused" check are automated heuristics over SQL
  text and rules-engine reasons, not human grading of every explanation.
- Constrained decoding makes invented IDs impossible by construction; the 0%
  rows confirm the mechanism works, not that the model learned to avoid them.

## Reproduce

```sh
uv run python -m dcma.benchmark --catalog-split all --strategy rules --output rules.json
uv run python -m dcma.benchmark --catalog-split all --strategy grounded \
  --evidence-mode retrieved --provider ollama --model qwen3:8b --num-ctx 32768 \
  --max-output-tokens 3400 --allow-model-calls --output grounded-qwen.json
uv run python scripts/score_llm_runs.py --rules rules.json grounded-qwen.json \
  --output score.json --markdown score.md
```

Scored summaries are in [`llm-eval-20261203/`](llm-eval-20261203/).
