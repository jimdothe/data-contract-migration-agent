# Research notes: improving a bounded local SQL agent

Primary-source versions checked on 2026-11-02. These papers inform engineering
choices; this project does not reproduce their systems or claim state-of-the-art
performance. Their models, training data, candidate budgets, datasets, and grading
protocols differ from our local Qwen3:8B experiments. Their reported scores are not
transferable to this project.

## Evidence map

| Primary paper and verified version | Relevant evidence | Implemented here / important boundary |
| --- | --- | --- |
| Talaei et al., [CHESS: Contextual Harnessing for Efficient SQL Synthesis](https://arxiv.org/abs/2405.16755v3), v3, 2024-11-25; first submitted 2024-05-27 | Separates information retrieval, schema selection, candidate generation/revision, and LLM-generated natural-language unit testing. Deployment configurations trade context and inference work against available resources. | Published metadata, metadata-only BM25/optional hybrid retrieval, bounded value lookup, compilation, and repair follow the grounding direction. We do **not** implement CHESS's learned components, full agent ensemble, or LLM-generated unit-test selector. Our deterministic checks are narrower, independently inspectable safeguards. |
| Pourreza et al., [CHASE-SQL: Multi-Path Reasoning and Preference Optimized Candidate Selection in Text-to-SQL](https://arxiv.org/abs/2410.01943v1), v1, 2024-10-02 | Diversifies generation through decomposition, query-plan reasoning, and instance-specific synthetic examples; selects through a fine-tuned pairwise comparison model. Candidate availability and final selection are distinct bottlenecks. | The opt-in verified workflow requests up to three alternative formulations under **one shared budget**. It prioritizes contradictions, then complete-result agreement among distinct SQL candidates, then stable order. It is not CHASE's trained selector: no training or synthetic benchmark examples. Evaluator-only oracle-at-k diagnoses the selection gap; labels never enter runtime ranking. |
| Yao et al., [Arctic-Text2SQL-R1: Simple Rewards, Strong Reasoning in Text-to-SQL](https://arxiv.org/abs/2505.20315v2), v2, 2026-01-12; first submitted 2025-05-22 | Uses execution-based reinforcement learning, curated data, and strong initialization for SQL-specialized models including 7B. Separately studies value retrieval and majority voting, with eight generations in the inference-time extension. | Supports testing a SQL-specialized small model before adding orchestration complexity. We have not trained or evaluated Arctic checkpoints. Our bounded three-candidate heuristic is not its eight-generation voting experiment; enabling a generic model's thinking mode does not reproduce its training. |
| Zhu, Jin, Choi, and Kang, [Human-Level Text-to-SQL via Reinforcement Learning on Verified Data, Without Pipeline Engineering](https://arxiv.org/abs/2603.20004v4), v4, 2026-08-21; first submitted 2026-03-20 | The current ReViSQL-BIRD paper emphasizes expert-corrected BIRD-Platinum training data, result-reward false positives, SQL-equivalence verification, and external-knowledge use. Its large-model training and Arcwise-Plat evaluation are not our Mini-Dev setup. | Motivates treating publisher references and single-database result equality as imperfect evidence, not universal semantic truth. We preserve publisher data and provenance rather than rewriting labels. No expert relabeling, RL training, or formal SQL-equivalence solver is implemented. Older indexed titles/headline claims should not replace this version. |
| Yin et al., [Probing Ambiguity: Adversarial Intent Resolution for Robust Text-to-SQL](https://arxiv.org/abs/2610.24248v1), v1, 2026-10-16 | AIR constructs alternative interpretations, executes their SQL to identify divergent outcomes, and synthesizes contrastive clarification questions without task-specific training. It evaluates ambiguity on AMBROSIA and AmbiQT. | Our UI supports manual **Clarify and retry**, retaining the previous run and requiring renewed consent. It does not discover competing intents, automatically generate AIR-style clarifications, or measure ambiguity-resolution quality. Candidate agreement alone can conceal a shared mistaken interpretation. |

## Project-specific evaluation choices

Capability-first protocol testing is our experimental discipline, not a claimed
paper reproduction: attest the local model and digest; compare Decision versus
SQL-only responses and thinking off/on explicitly; keep data, grounding, budgets,
and failure denominators fixed. Protocol compliance, executable SQL, and answer
correctness are separate metrics. An implemented profile or passing software test
is not a measured accuracy result.

The [semantic compatibility audit](../reports/bird-semantic-compatibility-final-audit.json)
found active substantive request-to-AST checks on only **10/100 publisher reference
queries**. Literal suggestions and parser failures do not count as semantic
coverage. A clean review therefore cannot certify intent. Conservative findings,
unknown-analysis abstention, and manual clarification expose uncertainty; they do
not establish a complete semantic contract. Advisory counts are not calibrated
risk scores.

The exposed 100 questions are development material. The separately
[frozen 24-question project holdout](../benchmarks/bird-qwen3-holdout24.json)
records source identities and exclusions; keep it out of tuning and report only
the matching frozen experiment. This is not an official blind BIRD test, and model
pretraining contamination remains unknown. Preserve earlier snapshots when making
changes. See [verified workflow](verified-workflow.md) for runtime boundaries and
[local benchmark protocol](local-benchmark.md) for measurement details.
