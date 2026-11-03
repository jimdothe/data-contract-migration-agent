# Evaluation plan

The development evaluator measures downstream impact assessment on two scoped Spider-derived dbt projects. Database records and transformation SQL come from the benchmark; the proposed contract changes and expected labels are authored for this project's task. Results are not official Spider scores.

## Initial cases

Each project has six cases: a used-column rename, an unused-column rename, an incompatible numeric-to-text change, a lossless key widening, a nullability tightening, and a nullability relaxation with a permitted-null challenge. `benchmarks/cases.json` records each request, expected model classifications, independently specified execution observations, and rationale.

The twelve cases are a development set. Both projects are visible during implementation, so they do not measure generalization to unseen schemas. The separate frozen catalog extension below adds project-family splits; further evaluation still needs broader type, constraint, metadata-quality, and ambiguity coverage. TPCH variants must remain in the same split.

## Establishing expected outcomes

Expected model labels are written before running the execution oracle. `dcma.oracle` does not derive labels from the runtime agent's dependency extractor. It verifies those expectations by applying DDL to a database copy and rebuilding the original compiled transformations.

For each model the oracle records `failed`, `blocked`, `changed`, or `unchanged`. A failed parent makes downstream models blocked. Successful outputs are compared against the baseline with bidirectional `EXCEPT ALL`, preserving duplicates and nulls while ignoring row order. Column names and types are checked separately. The pilot explicitly allows INTEGER-to-BIGINT output widening when values remain equal; every other output type change is treated as a difference. No floating-point tolerance is used in the current pilot; single-thread execution and stable ranking make exact comparisons reproducible in the pinned runtime.

Constraint relaxation is evaluated twice: first with no changed rows, then with a challenge that replaces existing benchmark values with NULL. The TPCH challenge nulls returned-item order keys; the MRR challenge nulls the first subscription's amount. These mutations are recorded, not presented as original benchmark data. A changed result under an allowed future value supports `potentially_breaking`; it does not establish a violated business invariant unless such an invariant is separately specified.

The two relaxation cases establish NOT NULL on their source-column copies before dropping it, since the original tables are nullable. This starting precondition is part of the public scenario. The implemented benchmark harness creates that input in a disposable copy before permitting read-only agent inspection. Original baseline fingerprints plus the recorded precondition identify the Phase 2 scenario.

The oracle's frozen compatibility definition and the current solver's project policy remain distinct. The default policy can accept verified lossless signed integer widening for the current snapshot only after completed output-schema and read-only current-value checks. A project can set `allow_lossless_integer_widening=false` to retain strict output-contract review. Lossless source values alone, uncompleted probes, decimal conversions, future data and fixed external type contracts do not establish compatibility. Record the chosen policy with each run, including comparisons against an earlier strict-policy checkpoint. Predictions are scored against unchanged gold labels; abstentions or disagreements must not be hidden by relabeling the dataset.

## Scoring assessments

`dcma.evaluate` accepts a JSON array of typed assessments. It checks each request against its case, validates provenance against the baseline, requires every selected model to be classified, verifies file quotations, and checks dependency-path edges against the dbt manifest.

| Metric | Definition |
| --- | --- |
| Task success | Every expected model has the correct classification, the coverage and provenance match, and all citations and paths pass integrity checks. |
| Impact precision | Correctly flagged impacted models divided by all flagged models. |
| Impact recall | Correctly flagged impacted models divided by all expected impacted models. |
| Classification accuracy | Correct classifications divided by the total expected model classifications. |
| False-safe count | Expected confirmed or potential impacts reported as compatible. |
| Evidence validity | Fraction of findings with authentic quotations and valid supplied paths. |

Micro impact metrics aggregate TP, FP, and FN across cases. When no impacts are predicted, precision is defined as 1; recall and task success still penalize missed impacts. Missing or invalid reports count as failed tasks and missed impacts. Duplicate or unknown case IDs are rejected. Unknown classifications are valid application outputs but do not earn correctness credit for these fully specified development cases.

Citation and path checks establish authenticity, not semantic entailment of the explanation. A real quote can still be used in an incorrect argument. Later evaluation needs independent review of causal explanations and column-level paths. Current paths are resource-level dbt paths, and the scorer does not claim to verify complete column-level lineage.

## Evaluator controls

Tests supply known labels directly to create a positive scorer control. This control should score all twelve cases correctly; it is not an agent run. An all-compatible control must fail the six impact cases. Other negative controls omit findings, invent citations and paths, use stale fingerprints, omit cases, duplicate IDs, and introduce false positives.

Separate execution tests verify that all twelve authored observation sets match actual rebuilds. Row-comparison unit tests ensure duplicate counts, nulls, and unexpected output-schema changes are not ignored. Baseline tests verify manifest/catalog generation, source fingerprints, model scope, and upstream dbt test results.

## Implemented agent comparisons and remaining evaluation

The investigation tools, deterministic rules, bounded ReAct baseline, and staged workflow are implemented. `dcma.benchmark` can compare them using the same public cases and configured per-case tool, token, time and repair budgets. Native local Ollama is the opt-in model provider; benchmarking either local or hosted models requires `--allow-model-calls`. Rules make no model calls. The runner records first-attempt success, bounded repair, tool calls, latency, observed tokens, unknown-usage failures and provider metadata. Per-case limits are not a suite-wide spending or runtime cap, and a provider request that fails may still have consumed unreported tokens.

Runtime tools expose only public requests, registered source/model inputs, and permitted metadata. They do not expose expected labels, oracle reports, reference outputs, or evaluator controls. The allowlist limits what the model can inspect; the evaluator host still reads reference labels to score predictions. This separation is not a claim of operating-system isolation from an adversarial host. Model SQL and metadata remain untrusted and potentially sensitive. Complete scope, citations, dependency paths, strict typed actions, snapshot consistency and final agreement with mechanical labels are validated before accepting an assessment. The model explains policy-constrained findings; these scores are not measurements of independent LLM risk classification or explanation correctness.

Lineage-first lexical retrieval is implemented for the staged workflow. It selects source lines but retains every registered model, dependency path, usage uncertainty and mechanical finding; if required evidence cannot fit, the run fails instead of discarding scope. It does not establish an embedding or SQL-answer accuracy benefit. An honest future comparison should hold model identity, case IDs and budgets fixed when comparing full versus retrieved evidence, and independently review explanatory support rather than counting authentic citations as correct reasoning. Original BIRD text-to-SQL scores do not measure this migration task.

The [intermediate conservative rules checkpoint](../reports/migration-rules-refocus320-v2.json) completed the frozen 320-case suite without model inference: 180/320 exact case matches, 83.507% model-classification accuracy, zero known false-safe findings and five compatible predictions against unknown references. This is historical, not the current source's score; the later schema/source/value checks, SQL coverage and project policy require a fresh frozen-source measurement. The [older summary](../reports/catalog-rules-summary.json) recorded 218/320, one known false-safe finding and 15 such unknown-reference claims. Use the [migration refocus report](../reports/migration-refocus.md) for the latest verified results, scope and denominator. Zero observed false-safe findings does not demonstrate universal safety. The expanded LLM migration comparison and independent causal-explanation review remain unmeasured.

Runtime schema probes do not replace the execution oracle: they describe supported
SELECTs over empty private DuckDB catalogs after strict baseline/catalog alignment,
without copying customer rows, running model result queries or applying customer
DDL. A changed output contract and a failed parent build are distinct facts;
successful binding does not prove value equivalence or cast feasibility. The
separate strict source-constraint gate can block a NOT NULL proposal despite
all-compatible independent model findings, or require review when its current-source
predicate is missing/incomplete. That gate must not manufacture downstream labels
to improve classification scores. Tests of these boundaries are software evidence,
not new benchmark cases or model accuracy.

The runtime current-value probe is also distinct from the mutation/rebuild oracle:
it compares allowlisted registered SELECTs over current rows using internal
bidirectional `EXCEPT ALL`, without customer DDL, source-row copies or raw
result-row output. Equality must be completed and paired with output-schema
checks under the recorded project policy. It is evidence about the current
snapshot, not future values or external fixed-type contracts. Incomplete checks
remain unknown rather than silently receiving equality credit.

## Catalog extension

`benchmarks/catalog-cases.json` is a separate frozen 320-case extension with
family-level splits. Unlike the twelve manually specified pilot cases, these
requests are selected before execution and labeled automatically from an
independent database oracle. `ColumnAnalyzer` and the predictor's classification
rules are not used to create expected labels. See `docs/catalog-expansion.md` for
the exact output-schema, snapshot-compatibility and permitted-null witness policy.

Reference `unknown` classifications are excluded from binary impact confusion
counts rather than being treated as safe negatives. They still participate in
task/classification scoring. Compatible predictions against unknown references
are reported as unwarranted safe claims. Missing reports remain failures. Split
metrics are reported separately; the extension is not an official or externally
blind Spider evaluation. The original pilot remains unchanged.

The expanded requests, gold labels, prepared model SQL and databases are also unchanged by the current solver measurement. Catalog provenance is checked against the preserved historical preparation lock and recipe hashes. Current solver source hashes, `uv.lock` and installed distribution versions are recorded separately; the historical build lock identifies fixture preparation, not the runtime that executed this new measurement. Save every new result to fresh create-only output paths and preserve existing reports, including failures.
