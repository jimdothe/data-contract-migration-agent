# Migration operations and historical benchmark reference

Assess how a proposed source-column rename, type change, or nullability change affects downstream dbt datasets. Each assessment identifies model-level findings, explains inspected SQL usage, and cites dependency paths and source files. The filename is retained for existing links; migration-risk assessment is the project's current focus, not a deprecated feature.

The local application includes read-only investigation tools, deterministic review gates, optional bounded local-model workflows, a CLI, a benchmark runner, an API, and a web interface. The original benchmark environment and independent evaluator remain separate from agent inputs. See the [migration refocus report](../reports/migration-refocus.md) for current measurements and [implementation status](implementation-status.md) for verification and remaining work.

## Run an investigation

After preparing the benchmark environment below:

```sh
uv run dcma investigate --request examples/rename-request.json --strategy rules
uv run dcma serve
```

Open <http://127.0.0.1:8000>. Select a project, source, column and proposed change. The default rules strategy makes no model calls and needs no key. The page shows classifications, dependency paths, SQL citations, deterministic review gates, limitations, progress and local run history. It can export the assessment as JSON. The server binds to loopback only.

For an optional local-model explanation, explicitly choose `workflow` and an already installed Ollama model. The application does not download models:

```sh
uv run dcma investigate --request examples/rename-request.json \
  --strategy workflow --provider ollama --model qwen3:8b \
  --evidence-mode retrieved --output .runs/customer-rename-local-001.json
```

`workflow` gathers mandatory evidence before model assessment; `react` lets the model choose inspection actions within the same tool and validation boundaries. Both use strict typed actions, not general code execution. Native Ollama is the default provider for these opt-in strategies, restricted to a loopback daemon with model-identity preflight. The local web UI supports this local provider and requires explicit consent before sharing SQL and metadata. The CLI's choice of an LLM strategy is its explicit opt-in. Read-only rules remain the application default.

An explicit CLI `--provider openai --model MODEL_NAME` remains available for separately authorized hosted use and requires `OPENAI_API_KEY`; it is not the UI or application default. Hosted calls use `store=False`, which is not a zero-data-retention agreement. Connection strings, API keys and raw source rows are not included in inspection results, but model SQL and metadata can themselves be sensitive. Review those inputs before enabling either provider. Output files are create-only: select a fresh filename for every run, including failures.

Final LLM classifications are constrained by conservative mechanical analysis, including abstention on unsupported cases. The model explains findings and selects source-line IDs; the application attaches exact quotes and dependency paths. A contradiction triggers bounded repair and then fails closed. This does not guarantee that the mechanical policy has no false-safe findings. `mechanical_assessment` is available to both LLM strategies; the staged workflow obtains it automatically. This is a hybrid application, not an independent LLM predictor. The returned review is deterministic policy, not a second model's independent verdict or permission to migrate.

## Register a customer project

Copy and edit [examples/projects.json](../examples/projects.json). Point it at a local dbt project with freshly generated **compiled** `target/manifest.json` and `target/catalog.json`. Set the named connection environment variable, then start:

```sh
uv run dcma serve --config /absolute/path/to/projects.json
```

Supported connection formats are `duckdb:///absolute/path/database.duckdb` and `postgresql://...`. Set `dialect` to `duckdb` or `postgres` respectively. Credentials stay on the server; the browser selects registered projects rather than receiving or saving connection strings. Generate dbt artifacts outside this application; ingestion reads existing artifacts and never executes dbt macros. Uploading arbitrary dbt projects or connecting from the browser is not supported in this local release.

Use a least-privilege database role and stable snapshots. PostgreSQL connections enforce read-only transactions and statement timeouts, but PostgreSQL integration has not yet been exercised against a live server. PostgreSQL fingerprints describe metadata, not complete database contents. See [security boundaries](security.md).

The default project policy can accept verified lossless signed integer widening
for the current snapshot only after completed schema and read-only value checks.
Set the per-project JSON option `allow_lossless_integer_widening` to `false` for
strict output-contract review. The browser displays but cannot override policy.
Current equality does not cover decimal conversions, future values or external
fixed-type contracts. The value probe executes registered SELECT comparisons
read-only and returns no raw result rows; it is separate from metadata-only
`DESCRIBE` binding and from the evaluator's disposable mutation/rebuild oracle.

## Compare strategies

```sh
uv run python -m dcma.benchmark --strategy rules --output .runs/benchmark-rules.json
uv run python -m dcma.benchmark --strategy workflow --provider ollama \
  --model qwen3:8b --allow-model-calls --output .runs/benchmark-workflow-local-001.json
uv run python -m dcma.benchmark --strategy react --provider ollama \
  --model qwen3:8b --allow-model-calls --output .runs/benchmark-react-local-001.json
```

Model benchmarks require `--allow-model-calls` even for Ollama. Set matching case inputs and per-case budgets for a comparison; these limits do not impose a suite-wide runtime or spending cap. Choose fresh `--output` and `--summary-output` paths: existing files and symlinks are rejected. The evaluator creates explicit starting NOT NULL preconditions in disposable copies before exposing those scenarios to the agent. Labels and oracle outcomes are not exposed by runtime tools. The runner records task success, precision/recall, false-safe findings, classifications, validation repairs, latency and token counts. Hosted monetary cost remains unknown unless explicit per-million-token prices are supplied; local inference has no external API fee, not zero hardware or energy cost. Failed calls can consume tokens, and unknown usage is retained as incomplete rather than treated as free.

Use `--cases /path/to/labeled-suite.json --config /path/to/projects.json` for other registered project families. A custom suite contains `split` and `cases`; each case includes a public `request` and evaluator-only `expected` model classifications. The expanded catalog now has a local family-held-out split; it is not an external blind benchmark.

## Expanded Spider2 catalog benchmark

The [catalog expansion](catalog-expansion.md) adds **320 execution-verified scenarios across 11 project families, 45 models and about 6.2 million source rows**, separate from the original 12-case pilot. There are 175 development, 30 validation and 115 held-out-family cases. These are our migration requests on Spider2 SQL/data, not official Spider tasks.

For a new read-only rules measurement against the already prepared frozen catalog:

```sh
uv run python -m dcma.benchmark --strategy rules --catalog-split all \
  --output .runs/catalog-rules-local-001.json \
  --summary-output .runs/catalog-rules-local-001-summary.json
```

The preserved [historical rules summary](../reports/catalog-rules-summary.json) matched 218/320 tasks, with one known false-safe model finding and 15 compatible claims against unresolved reference labels. These are historical solver results, not the current score.

An [intermediate conservative refocus check](../reports/migration-rules-refocus320-v2.json) completed all 320 cases without model calls: **180/320 exact case matches (56.25%)**, **83.507% model-classification accuracy**, **zero known false-safe findings**, and **five compatible claims against unknown reference labels**. This was the first conservative-policy checkpoint, **not the current source's score**: schema-only binding, source-constraint gating and additional generic SQL coverage were added afterward. Use the [migration refocus report](../reports/migration-refocus.md) for the latest frozen-source measurement and its exact scope. Consumed integer widening still requires explicit compatibility evidence; zero observed false-safe findings in a checkpoint is not proof of deployment safety. Unknown reference labels and automatically execution-derived outcomes require caution and human review. No expanded local-model migration sweep has been measured.

The catalog requests, expected labels, prepared SQL, databases and existing reports remain frozen. Do not rerun catalog preparation/oracle generation merely to measure a solver. Historical preparation uses the preserved [build-lock identity](../benchmarks/catalog-build-runtime.json) and `benchmarks/catalog-build-uv.lock` to reconstruct the existing input-recipe hashes. The benchmark records the current installed dependencies and current `uv.lock` separately; verifying the old build recipe does not mean the old runtime executed today's measurement or that the two runtimes are equivalent.

## Start the benchmark environment

Install [uv](https://docs.astral.sh/uv/). The following are the original pilot setup commands for a fresh workspace without prepared fixtures, not a request to regenerate the preserved catalog or overwrite saved results:

```sh
uv sync --locked
uv run python -m dcma.acquire
uv run python -m dcma.prepare
uv run python -m dcma.oracle
uv run pytest -q
uv run ruff check src tests
```

Acquisition downloads the approximately 378 MB starting-database archive linked by Spider 2.0-DBT, extracts only the selected databases, verifies recorded SHA256 checksums, and retrieves the selected project files at a pinned Git revision. No cloud database, LLM account, Docker daemon, or GPU is required. Generated databases and runtime files are ignored by Git.

`prepare` builds source-only databases, runs dbt builds and upstream tests, and generates `manifest.json` and `catalog.json`. Completed baselines are reused only after their integrity and preparation scope are checked. An interrupted preparation fails explicitly rather than overwriting an existing directory; preserve that directory under `.runs/` before retrying. For historical-fixture reproduction, follow the recorded preparation recipe and lock; `uv sync --locked` alone installs the current checkout's dependencies, not the historical catalog build environment.

## Selected benchmark scope

| Project | Source data | Executable models |
| --- | --- | --- |
| `tpch001` | Original `lineitem`, `orders`, `supplier`, and `part` tables | `order_line_items`, `monthly_return_revenue`, `SUPPLIER_RETURNS` |
| `mrr001` | Original `subscription_periods` table | `util_months`, `customer_revenue_by_month`, `customer_churn_month` |

Data and SQL come from [Spider 2.0-DBT](https://github.com/xlang-ai/Spider2/tree/cafb867313aab4e674652054198f383cf4018943/spider2-dbt), revision `cafb867313aab4e674652054198f383cf4018943`.

The incomplete final `mrr.sql` is excluded, along with the prebuilt result tables bundled in the starting MRR database. No replacement MRR calculation is invented. The prepared TPCH supplier report adds stable tie-break keys; the MRR date spine uses a fixed cutoff. Every included source file and preparation change is fingerprinted in the baseline provenance.

These are project-authored impact-analysis cases on benchmark data, not original Spider tasks or official Spider leaderboard scores. The 12 cases are development fixtures, not a held-out generalization benchmark.

## Files and outputs

- [Version one specification](v1-spec.md): supported behavior and investigation contract.
- [Evaluation plan](evaluation-plan.md): cases, ground truth, metrics, and limitations.
- [Benchmark environment](benchmark-environment.md): exact source locations and preparation decisions.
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

See [third-party provenance](../THIRD_PARTY.md) before redistributing upstream files or data.
