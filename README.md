[![Data Contract Migration Agent. A customer ID rename breaks two downstream models.](docs/assets/dcma.svg)](https://jimdothe.github.io/data-contract-migration-agent/)

[![CI](https://github.com/jimdothe/data-contract-migration-agent/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jimdothe/data-contract-migration-agent/actions/workflows/ci.yml)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-256384)](pyproject.toml)
[![Release](https://img.shields.io/github/v/release/jimdothe/data-contract-migration-agent?color=087264)](https://github.com/jimdothe/data-contract-migration-agent/releases/latest)
[![License MIT](https://img.shields.io/badge/license-MIT-087264)](LICENSE)

**[Try the interactive demo](https://jimdothe.github.io/data-contract-migration-agent/)** · [Quick start](#quick-start) · [Pull request checks](docs/ci.md) · [Documentation](docs/guide.md) · [Changelog](CHANGELOG.md)

DCMA reviews proposed column changes against a registered dbt project. It traces downstream dependencies, checks compiled SQL and shows the source lines behind each finding. The review runs locally, without a model or API key. An optional local LLM can explain the evidence.

## A rename in review

Suppose you rename `subscriptions.customer_id` to `subscriber_id`. Which models need a patch?

| Model | Result | Why |
| --- | --- | --- |
| `customer_revenue` | **Breaking** | The projection and grouping key still use `customer_id`. |
| `renewal_queue` | **Breaking** | The queue still selects the old column. |
| `plan_totals` | Compatible | The query counts rows by plan. |

[Inspect the SQL](https://jimdothe.github.io/data-contract-migration-agent/#rename) or compare [an integer widening](https://jimdothe.github.io/data-contract-migration-agent/#widen) with [a new NOT NULL constraint](https://jimdothe.github.io/data-contract-migration-agent/#constraint). The browser demo replays four recorded assessments of synthetic data. The local app runs fresh investigations.

## Quick start

```sh
git clone https://github.com/jimdothe/data-contract-migration-agent.git
cd data-contract-migration-agent
docker compose up --build
```

Open **<http://127.0.0.1:8863>**. Select `customer_id`, enter `subscriber_id` and click **Investigate impact**. Expect two breaking findings and one compatible model. Stop with `docker compose down`. Sample data and job history are temporary.

Prefer Python? With [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12, run these from the repository root instead of Docker.

```sh
uv sync --locked
uv run dcma-demo
```

For a terminal review, run `uv run dcma-check --demo examples/changes/rename.json`. The example exits **1** because the rename breaks two models. Try `examples/changes/widen.json` for a passing example. [Connect your own dbt project](docs/guide.md#register-existing-customer-dbt-metadata) when you're ready to leave the sample warehouse.

## How a decision is made

![Request and dbt artifacts feed lineage analysis, verification and a deterministic review. A local LLM can explain cited evidence.](docs/assets/architecture.svg)

- **Trace dependencies.** DCMA reads a compiled dbt manifest, catalog and model SQL. It checks every model in the registered scope and reports missing evidence.
- **Check the proposed schema.** DuckDB binds SQL against private empty catalogs. Separate read-only checks test current values and source constraints where applicable.
- **Review the result.** Confirmed failures block a change. Potential impacts or missing evidence require review. A compatible result covers only the inspected scope. DCMA never executes or approves a migration.

[Detailed architecture](docs/migration-workflow.md) · [Local UI screenshots](docs/guide.md#demo-screenshots) · [Security boundaries](docs/security.md)

## Evaluation

| Rules-engine metric | Recorded result |
| --- | ---: |
| Exact assessments on the full catalog | **289 / 320 (90.3%)** |
| Correct model classifications | **1,295 / 1,340 (96.6%)** |
| Known impacted models detected | **215 / 215** |
| Known impacts labeled compatible | **0** |
| Exact assessments on local held-out families | **92 / 115 (80.0%)** |

These are [recorded results](reports/migration-refocus.md) on project-authored changes using Spider2-DBT fixtures. The full catalog includes development cases. Five findings labeled compatible had unknown reference labels. The held-out aggregate was observed during development. These figures do not establish safety on a new warehouse.

**Local LLM evaluation.** With constrained output, Qwen3 8B and Llama 3.1 8B each produced a valid first response on all 320 cases. On the 290 matched cases, retrieval reduced median input tokens by 28–30%. Rules determine the risk labels, so this [separate experiment](reports/llm-evaluation-20261203.md) measures response validity and citation quality.

## Integrations and limits

| Interface | Supported scope |
| --- | --- |
| [DuckDB and PostgreSQL](docs/guide.md#register-existing-customer-dbt-metadata) | DuckDB supports schema and value checks. PostgreSQL covers read-only metadata, NULL inspection, cancellation and review gates. |
| [Apache Iceberg and Hive](docs/guide.md#apache-iceberg-sources-and-hive-migration-readiness) | Check Iceberg schema evolution or assess an exported Hive Metastore inventory. |
| [GitHub Actions](docs/ci.md) | Review explicit JSON proposals in a PR and display an evidence table in the job summary. |
| [MCP](docs/guide.md#evidence-retrieval-and-mcp) and [Ollama](docs/guide.md#optional-local-qwen-explanations) | Inspect registered metadata through read-only tools or generate grounded explanations locally. |

Consumers outside the registered graph, such as dashboards and application queries, need separate review. [Coverage and limitations](docs/guide.md#scope-and-limitations) · [Roadmap](docs/roadmap.md)

## Contributing

Start with the [contributor guide](CONTRIBUTING.md) or [open an issue](https://github.com/jimdothe/data-contract-migration-agent/issues). For the separate BIRD text-to-SQL experiment see [the analytics documentation](docs/bird-project.md).

Project code is available under the [MIT license](LICENSE). See [NOTICE](NOTICE) and [third-party terms](THIRD_PARTY.md) for upstream data and software.
