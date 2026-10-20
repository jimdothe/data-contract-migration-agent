# Benchmark environment

The pilot uses source records and transformation code from Spider 2.0-DBT's `tpch001` and `mrr001` projects. It retains DuckDB instead of porting the SQL to another database before evaluation.

## Upstream sources

- Repository: <https://github.com/xlang-ai/Spider2>
- Pinned revision: `cafb867313aab4e674652054198f383cf4018943`.
- Projects: `spider2-dbt/examples/tpch001` and `spider2-dbt/examples/mrr001`.
- Database instructions: `spider2-dbt/README.md` at the same revision.
- Starting archive: `DBT_start_db.zip`, Google Drive ID `1N3f7BSWC4foj-V-1C9n8M2XmgV7FOcqL`.
- Starting archive SHA256: `143d0d4f6410f233a8969a27b4295695a4d7f3f7381143922bbc4486381c4375`.

`dcma.acquire` verifies source files against their Git blob IDs and records SHA256 values. The archive checksum pins the separately hosted input because a Git revision alone cannot pin a Google Drive download. The script extracts only the two selected database members and leaves unrelated projects compressed. It does not execute upstream setup scripts.

The optional upstream `dbt_gold.zip` is not needed or downloaded for the impact pilot. Published reference-output scoring is a different task from impact assessment.

## Original data

| Project | Source table | Rows |
| --- | --- | ---: |
| TPCH | `lineitem` | 756319 |
| TPCH | `orders` | 840499 |
| TPCH | `supplier` | 10000 |
| TPCH | `part` | 200000 |
| MRR | `subscription_periods` | 121 |

These are the selected archive's actual records, without a sample generator or fabricated replacement database. Other TPCH source tables remain in the untouched starting database but are not copied into the scoped baseline.

The starting MRR database contains `mrr`, `customer_revenue_by_month`, `customer_churn_month`, and `util_months` result tables. Preparation copies only `subscription_periods` into a fresh database, then regenerates the selected complete models. Prebuilt results are not used as labels or supplied as hidden answers to an agent.

## Included transformations

TPCH includes `order_line_items`, `monthly_return_revenue`, and `SUPPLIER_RETURNS`. Its other supplier models and incomplete task targets are excluded from this pilot's declared lineage scope.

MRR includes `util_months`, `customer_revenue_by_month`, and `customer_churn_month`, plus the two models' upstream YAML tests. The final `models/mrr.sql` ends with an unfinished CTE and is not runnable. That file, its YAML referencing unavailable dbt-utils macros, and unrelated macros are excluded. The project does not claim to complete the original MRR benchmark task.

## Preparation changes

1. A minimal dbt project and profile are generated for each selected subgraph. This replaces legacy project settings and uses an absolute path to the local working database.
2. Source declarations are restricted to the included source tables. Model SQL remains traceable to its upstream file.
3. MRR's `util_months.sql` replaces `current_date` with `DATE '2025-01-01'`. The fixed date prevents the date spine from changing between evaluation runs.
4. TPCH's supplier report adds `supplier_id, part_id` to its existing `ROW_NUMBER` ordering. This resolves equal-ranked rows at the top-ten cutoff.
5. Both dbt task concurrency and DuckDB engine threads are set to one. Exact floating-point sums otherwise varied across equivalent rebuilds and produced false output differences.

The original files are retained unchanged under `.data/upstream/`. `benchmarks/environment.json` records the preparation recipe, and each baseline's `provenance.json` records the original and prepared file hashes. Superseded local preparation attempts, if present, are retained under `.runs/superseded-baselines/`.

## Baseline artifacts

Each `.data/baselines/<project>/` contains the prepared project, regenerated database, `target/manifest.json`, `target/catalog.json`, `target/run_results.json`, command logs, and provenance. `reports/baseline.json` summarizes source counts, output counts, file changes, hashes, and command outcomes. Manifest hashes identify the local generated snapshot; timestamps and absolute paths mean generated metadata is not expected to be byte-identical across machines.

The TPCH output row counts are 756319 intermediate rows, 24 monthly report rows, and 240 supplier report rows. MRR produces 85 date-spine rows, 358 customer revenue rows, and 52 churn rows. All 17 selected upstream MRR tests must pass at baseline.

## Baseline integrity

The evaluator verifies database, source-file, manifest, and catalog hashes before using a baseline. It copies the database to a temporary directory, attaches the baseline read-only, removes every derived output in the copy, applies a proposed source change, and rebuilds in dependency order using dbt's compiled SQL. A failed parent blocks its descendants; old output tables cannot conceal the failure.

Current baselines are immutable inputs. If a preparation recipe changes, preserve the generated baseline directory under `.runs/` and rebuild it with `dcma.prepare`. Acquisition and preparation do not modify the user's other databases.
