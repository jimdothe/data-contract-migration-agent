# Evaluation plan

The development evaluator measures downstream impact assessment on two scoped Spider-derived dbt projects. Database records and transformation SQL come from the benchmark; the proposed contract changes and expected labels are authored for this project's task. Results are not official Spider scores.

## Initial cases

Each project has six cases: a used-column rename, an unused-column rename, an incompatible numeric-to-text change, a lossless key widening, a nullability tightening, and a nullability relaxation with a permitted-null challenge. `benchmarks/cases.json` records each request, expected model classifications, independently specified execution observations, and rationale.

The twelve cases are a development set. Both projects are visible during implementation, so they do not measure generalization to unseen schemas. Later evaluation must add held-out project families and broader type, constraint, metadata-quality, and ambiguity cases. TPCH variants must remain in the same split.

## Establishing expected outcomes

Expected model labels are written before running the execution oracle. `dcma.oracle` does not derive labels from a future agent's dependency extractor. It verifies those expectations by applying DDL to a database copy and rebuilding the original compiled transformations.

For each model the oracle records `failed`, `blocked`, `changed`, or `unchanged`. A failed parent makes downstream models blocked. Successful outputs are compared against the baseline with bidirectional `EXCEPT ALL`, preserving duplicates and nulls while ignoring row order. Column names and types are checked separately. The pilot explicitly allows INTEGER-to-BIGINT output widening when values remain equal; every other output type change is treated as a difference. No floating-point tolerance is used in the current pilot; single-thread execution and stable ranking make exact comparisons reproducible in the pinned runtime.

Constraint relaxation is evaluated twice: first with no changed rows, then with a challenge that replaces existing benchmark values with NULL. The TPCH challenge nulls returned-item order keys; the MRR challenge nulls the first subscription's amount. These mutations are recorded, not presented as original benchmark data. A changed result under an allowed future value supports `potentially_breaking`; it does not establish a violated business invariant unless such an invariant is separately specified.

The two relaxation cases establish NOT NULL on their source-column copies before dropping it, since the original tables are nullable. This starting precondition is part of the public scenario and must be reflected in the future agent's runtime input. Original baseline fingerprints plus the recorded precondition identify the Phase 2 scenario; a later agent harness must create that input before permitting inspection.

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

## Future agent comparisons

After the investigation tools and agent exist, compare deterministic rules, a bounded ReAct baseline, and the stateful workflow under the same models, tools, context access, and budgets. Record first-attempt success, bounded repair success, tool calls, latency, tokens, and cost per successful task. Phase 2 does not contain predictions, token costs, or agent accuracy measurements.

The future runtime must expose only public requests, prepared source/model inputs, and permitted metadata. It must not mount expected labels, oracle reports, reference outputs, or the evaluator control reports. Folder separation alone is not a security boundary; the runtime must enforce filesystem and tool access when the agent is implemented.
