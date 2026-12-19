# Changelog

## 0.2.0 · 2026-12-19

### Added

- An [interactive demo](https://jimdothe.github.io/data-contract-migration-agent/) with four reproducible change reviews, model-level SQL evidence and downloadable results.
- A synthetic DuckDB warehouse for `dcma-demo` and Docker Compose. No fixture downloads, credentials or LLM are required after installation.
- `dcma-check` for Markdown reviews of JSON change proposals, with nonzero exits for breaking, uncertain and failed assessments. A read-only GitHub Actions workflow runs it on pull requests.
- [Iceberg schema evolution and Hive readiness](https://github.com/jimdothe/data-contract-migration-agent/pull/2), including offline metadata checks and an optional PyIceberg catalog connection.
- Container smoke tests, demo replay checks, distribution metadata, architecture artwork and contribution instructions.

### Changed

- The README now starts with a reproducible rename example. The [investigation guide](docs/guide.md) retains the detailed verification, evaluation and configuration instructions.
- The local UI and public explorer share a project mark. The public explorer serves synthetic results only.

## 0.1.0 · Initial development

Local dbt migration assessment, schema and value probes, deterministic review, optional grounded explanations, CLI, FastAPI and MCP interfaces.
