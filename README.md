# Data Contract Migration Agent

Assess how a proposed source-column rename, type change, or nullability change affects downstream dbt datasets. Each assessment will identify affected models, explain their SQL usage, and cite dependency paths and source files.

Phases 1 and 2 provide the investigation contract, two benchmark-derived DuckDB environments, and an independent evaluator. Agent reasoning, database connection management, an API, and a web interface belong to later phases.

## Start the benchmark environment

Install [uv](https://docs.astral.sh/uv/), then run these commands from this repository:

```sh
uv sync --locked
uv run python -m dcma.acquire
uv run python -m dcma.prepare
uv run python -m dcma.oracle
uv run pytest -q
uv run ruff check src tests
```

Acquisition downloads the approximately 378 MB starting-database archive linked by Spider 2.0-DBT, extracts only the selected databases, verifies recorded SHA256 checksums, and retrieves the selected project files at a pinned Git revision. No cloud database, LLM account, Docker daemon, or GPU is required. Generated databases and runtime files are ignored by Git.

`prepare` builds source-only databases, runs dbt builds and upstream tests, and generates `manifest.json` and `catalog.json`. Completed baselines are reused only after their integrity and preparation scope are checked. An interrupted preparation fails explicitly rather than overwriting an existing directory; preserve that directory under `.runs/` before retrying.

## Selected benchmark scope

| Project | Source data | Executable models |
| --- | --- | --- |
| `tpch001` | Original `lineitem`, `orders`, `supplier`, and `part` tables | `order_line_items`, `monthly_return_revenue`, `SUPPLIER_RETURNS` |
| `mrr001` | Original `subscription_periods` table | `util_months`, `customer_revenue_by_month`, `customer_churn_month` |

Data and SQL come from [Spider 2.0-DBT](https://github.com/xlang-ai/Spider2/tree/cafb867313aab4e674652054198f383cf4018943/spider2-dbt), revision `cafb867313aab4e674652054198f383cf4018943`.

The incomplete final `mrr.sql` is excluded, along with the prebuilt result tables bundled in the starting MRR database. No replacement MRR calculation is invented. The prepared TPCH supplier report adds stable tie-break keys; the MRR date spine uses a fixed cutoff. Every included source file and preparation change is fingerprinted in the baseline provenance.

These are project-authored impact-analysis cases on benchmark data, not original Spider tasks or official Spider leaderboard scores. The 12 cases are development fixtures, not a held-out generalization benchmark.

## Files and outputs

- [Version one specification](docs/v1-spec.md): supported behavior and investigation contract.
- [Evaluation plan](docs/evaluation-plan.md): cases, ground truth, metrics, and limitations.
- [Benchmark environment](docs/benchmark-environment.md): exact source locations and preparation decisions.
- `benchmarks/selection.json`: selected projects and pinned revision.
- `benchmarks/environment.json`: executable subgraphs and preparation recipe.
- `benchmarks/cases.json`: evaluator-only requests, expected labels, and observations.
- `schemas/`: generated JSON Schemas for requests and assessments.
- `reports/`: source checksums, baseline build evidence, and execution-oracle results.
- `.data/baselines/<project>/`: local databases, prepared dbt projects, and generated metadata.
- `.runs/`: disposable execution and evaluator control outputs.

## Use the evaluator

```sh
uv run python -m dcma.oracle --case mrr-nullability-relax
uv run python -m dcma.evaluate --reports path/to/assessments.json
```

Assessments must be a JSON array matching `schemas/assessment.schema.json`, with one report for each case. Missing cases count as failures. The scorer checks classifications, provenance, coverage, authentic SQL citations, and valid dependency paths. Citation authenticity does not establish that every natural-language explanation is correct.

After running tests, `.runs/evaluator-controls/correct.json` contains label-supplied control reports for exercising the scorer. They are not agent predictions:

```sh
uv run python -m dcma.evaluate --reports .runs/evaluator-controls/correct.json
```

## Development sequence

1. Investigation contract and boundaries.
2. Reproducible benchmark environment and independent evaluator.
3. Read-only investigation tools.
4. Agent workflow and CLI.
5. Comparative agent evaluation and held-out projects.
6. Application backend and database adapters.
7. Web interface.

See [third-party provenance](THIRD_PARTY.md) before redistributing upstream files or data.
