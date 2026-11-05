# Third-party attribution

## Jaffle Shop Classic validation fixture

The optional external-project smoke check downloads selected original SQL,
CSV seeds, project configuration and LICENSE from
[dbt-labs/jaffle-shop-classic](https://github.com/dbt-labs/jaffle-shop-classic)
at revision `fd7bfacae4f497ff044a6a0275268676bf1b64c3` under Apache License 2.0.
Git blob identities are recorded in `benchmarks/external-jaffle-shop-classic.lock.json`.
Upstream files and their full LICENSE stay under ignored local `.data/`;
they are not bundled or relicensed by this project. The evaluation adapter
registers unchanged seed tables as sources in separate generated metadata.
Migration requests and expected observations are project-authored. This small,
inspected tutorial-project check is not blind customer validation or an official
dbt benchmark.

## BIRD SQL Mini-Dev

- Publisher: BIRD Team.
- Dataset: <https://huggingface.co/datasets/birdsql/bird_mini_dev>
- Pinned revision: `5b256b5a9c17478f06ed6912612e9a14d17065c8` (2026 update).
- Dataset card license: **CC BY-SA 4.0**; retain upstream attribution and applicable
  share-alike obligations when redistributing data or adaptations. Underlying
  databases may also contain source-specific notices. This repository does not
  relicense those databases or bundle them into the software distribution.
- SQLite artifacts: publisher-linked `3036197201/bird-mini-dev-sqlite` images.
  Only original `opt/dii/seed.sqlite` files are extracted. No image entrypoint or
  setup script is executed; no substitute data is generated.
- Original annotations, schema map and prompt template are downloaded verbatim
  into ignored `.data/bird-mini-dev/upstream/`. Gold SQL stays evaluator-side.

Upstream citation:

```bibtex
@article{li2024can,
  title={Can llm already serve as a database interface? a big bench for large-scale database grounded text-to-sqls},
  author={Li, Jinyang and Hui, Binyuan and Qu, Ge and Yang, Jiaxi and Li, Binhua and Li, Bowen and Wang, Bailin and Qin, Bowen and Geng, Ruiying and Huo, Nan and others},
  journal={Advances in Neural Information Processing Systems},
  volume={36},
  year={2024}
}
```

## BIRD execution evaluator

Source: <https://github.com/bird-bench/mini_dev>, revision
`1c49a375e76c471e218564da3f4617513d33e371`, `evaluation/evaluation_ex.py`.
The original file is downloaded to ignored local storage and checksum verified.
Only its `calculate_ex` function is loaded for scoring; imports/CLI/database
credentials in upstream code are not executed. Its strict result-set equality
policy is preserved, including ignoring ordering and duplicate multiplicity.
The surrounding read-only execution harness and resource limits are this
project's implementation, not an official benchmark certification.

## Optional local model: Qwen3 through Ollama

- Model tag: [`qwen3:8b`](https://ollama.com/library/qwen3:8b), approximately
  8.2 billion parameters (the model listing reports 8.19B), Q4_K_M quantization.
- The publisher's model listing identifies the weights license as Apache License
  2.0. Retain the model's own license/notices when obtaining or redistributing
  weights; this repository's software license does not replace them.
- Ollama/model weights are not bundled in this repository or its Python wheel.
  The optional local provider calls a separately installed Ollama service using
  the model cached on the user's machine. `ollama pull qwen3:8b` is an explicit,
  separate download; recorded run metadata binds the installed model digest.
- A model's presence or general capability claims are not project benchmark
  results. Published BIRD question/reference/data artifacts remain unchanged.

## Legacy Spider2 work

Preserved original provenance notice:

This project retrieves selected files from [xlang-ai/Spider2](https://github.com/xlang-ai/Spider2) at revision `cafb867313aab4e674652054198f383cf4018943`. The upstream repository's root `LICENSE` states MIT License, copyright 2024 bird_sql. Acquisition retains that complete notice at `.data/upstream/LICENSE` and records its checksum in `reports/source-lock.json`.

The separately hosted `DBT_start_db.zip` contains the selected DuckDB databases. It is downloaded from the link in the pinned upstream instructions and fingerprinted separately. Large database binaries, archives, and upstream project downloads are kept locally under ignored `.data/`; they are not included in this repository's source files. Preserve relevant upstream notices and check any data-specific terms before redistributing downloaded data.

Project-authored preparation recipes, case changes, and evaluation labels are distinct from upstream benchmark tasks and answers. No claim of an official Spider leaderboard result is made.

The original migration project uses Spider 2.0-DBT at
`cafb867313aab4e674652054198f383cf4018943`. Its provenance and custom-case caveats
remain in `docs/legacy-migration.md`, `docs/benchmark-environment.md` and
`docs/catalog-expansion.md`. The custom migration cases are not BIRD tasks.
