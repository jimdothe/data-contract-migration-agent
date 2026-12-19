# Roadmap

These are proposed extensions. See the [investigation guide](guide.md) for current behavior.

| Area | Next milestone | Acceptance evidence |
| --- | --- | --- |
| Warehouse adapters | Add a Snowflake adapter with a read-only role and bounded queries. | Run isolated integration tests for identifiers, NULLs, timeouts and denied writes before claiming support. |
| Review automation | Derive proposals from versioned source contracts. | Compare against hand-authored requests and report ambiguous changes for review. |
| Observability | Aggregate per-investigation timings and review outcomes locally. | Exercise failure paths without persisting source data, SQL literals or secrets in metrics. |
| Distribution | Publish versioned PyPI packages from a trusted release workflow. | Check ownership and verify clean installs of both distributions before enabling publication. |

The current demo runs locally from a wheel or a checkout. GitHub Releases distributes the wheel and source archive. The public demo contains only recorded examples.
