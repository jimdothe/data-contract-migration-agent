# Review a schema proposal in a pull request

The [workflow](../.github/workflows/contract-review.yml) reads explicit JSON requests. It does not infer migrations from arbitrary SQL diffs. A PR that adds or changes a file under `changes/*.json` runs each request against the synthetic subscriptions project. With no requests, it runs the passing widening example and labels the summary as a demonstration.

## Try both outcomes

```sh
mkdir -p changes
cp examples/changes/rename.json changes/rename.json
uv run dcma-check --demo changes/rename.json
```

The rename blocks because `customer_revenue` and `renewal_queue` refer to the original column. Replace the proposal with [widen.json](../examples/changes/widen.json) to try a compatible change. Commit your example in a test branch, then open **Actions → Contract review → Summary** to see the model classifications, first SQL citations, elapsed time and review decision.

| Exit | Meaning |
| --- | --- |
| 0 | Every request is compatible within the registered scope. Deployment checks still apply. |
| 1 | At least one request is blocked or requires engineer review. |
| 2 | A request failed validation or inspection. Treat the review as incomplete. |

A nonzero exit fails the workflow. Repository maintainers decide whether to require the check before merging. No bot comments or repository write permissions are needed.

## Use a trusted project

Create a [registry](guide.md#register-existing-customer-dbt-metadata) with the relevant compiled artifacts, SQL files and a read-only database connection. Match the request's `project_id` to its registered ID. The CLI accepts multiple independent proposals.

```sh
uv run dcma-check --config /trusted/projects.json changes/*.json
```

Use an isolated runner, a trusted copy of DCMA and an immutable test snapshot. The sample workflow runs PR code with a synthetic database and no repository secrets. **Never add warehouse credentials to a job that checks out untrusted PR code.** Review the visibility of model names, filenames and source identifiers before publishing a job summary. For an Iceberg table, run the [combined CLI review](guide.md#apache-iceberg-sources-and-hive-migration-readiness) separately. The PR check covers the dbt review only.

## Refresh the interactive demo

```sh
uv run python scripts/build_demo.py
uv run pytest -q tests/test_demo.py
python3 -m http.server 8876 --bind 127.0.0.1 --directory demo
```

Open <http://127.0.0.1:8876>. The generator builds a fresh fixture and exports only the synthetic scenarios and their findings. CI compares the generated JSON with the checked-in copy and exercises the same cases through FastAPI. The Pages workflow publishes only `demo/` from the main branch. Never place private reports in that directory.
