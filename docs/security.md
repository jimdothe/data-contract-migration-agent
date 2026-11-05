# Local application security boundaries

This release is a single-user local prototype, not a hosted multi-tenant service.
The CLI refuses non-loopback server addresses. There is no production identity
provider, tenant isolation, TLS termination or remote secret manager. A security
review is required before remote deployment.

## Capabilities

The agent can inspect one registered source, traverse the selected dbt graph,
read allowlisted model SQL, trace columns, run fixed source-count/NULL predicates
and request bounded registered current-value checks. It has no shell, arbitrary
file-reading tool, arbitrary SQL tool, customer database mutation tool, browsing
tool or general code-execution tool. Tool dispatch validates names and arguments.

These checks have distinct capabilities:

- Schema-only binding creates private empty in-memory DuckDB catalogs and applies
  `DESCRIBE` to independently allowlisted registered SELECTs. It does not connect
  to customer rows, copy customer data or execute a customer migration. Private
  synthetic schema DDL is not customer DDL.
- Source inspection executes fixed metadata/count queries and a read-only current
  NOT NULL predicate. Bounded profiles remain samples; only a completed NULL
  absence predicate covers all current rows. No raw source rows are returned.
- The separate value probe does execute registered SELECT comparisons over current
  customer rows, inside a read-only database connection. It independently validates
  supported SQL/relations and compares original/counterfactual results internally
  with bidirectional `EXCEPT ALL`. Only completion/difference facts and sanitized
  reasons leave the probe: no raw query-result/witness rows, customer DDL or
  source/database copies. This is not an arbitrary SQL endpoint.

Customer DuckDB connections are read-only, with external file/network access
disabled, a memory limit and an interrupt timer. Private schema-probe connections
also disable extension loading and temporary disk use. PostgreSQL uses read-only
transactions, a connection timeout, statement timeout and a shared-deadline
cancellation watchdog. Live PostgreSQL 17 integration tests exercise these bounds
and refusal of writes; snapshot consistency remains unverified. Query timers and between-actions
guards are not a hostile-process sandbox or a guarantee about arbitrary UDFs.

CLI, web and MCP runtime operations share an absolute monotonic deadline, including
initial local fingerprinting and final freshness checks. File hashes check expiry
between 1 MiB reads; parsing and filesystem operations remain cooperative.
PostgreSQL connection timeouts round to whole seconds, with a minimum of one;
the cancellation watchdog starts after connection establishment. These are
process-local bounds, not a hard real-time or operating-system isolation claim.
Metadata browsing skips database hashing and explicitly reports its fingerprint
as uncomputed; metadata-only workspaces are rejected by assessment/proof paths.

Metadata and SQL are untrusted evidence. Prompts label them as data, not
instructions; safety does not depend on the model following this reminder. The
allowlisted tools cannot perform the disallowed actions even if the model asks.
Model source paths must stay inside the registered project root, including after
resolving symlinks. Artifact and model file sizes are limited. Selected model names
must be unique. Live source column names and types must match the dbt catalog.
Selected scope must include all ancestor models; omitted intermediates are rejected
rather than being mistaken for an independent source.
Original model SQL must match the manifest's raw SQL (ignoring outer whitespace);
edited source files require recompilation rather than silently using stale traces.
Final checks revalidate manifest/catalog/source identity and local DuckDB bytes.
This is not proof of complete semantic coverage or a PostgreSQL content snapshot.
Use artifacts from the intended environment and stable database snapshots.

## MCP source-read consent

The stdio server starts with current-source reads disabled. Its
`--allow-source-profile` flag covers **all** supported row-access operations:
bounded counts, complete NOT NULL predicates and implicit registered current-value
comparisons from `assess_change` or `retrieve_evidence`. Eligible integer-to-BIGINT
requests under the default verified-widening policy are rejected before a value
query can run unless this operator consent is enabled. The gate uses validated
source type metadata, not a sample of the rows, to decide whether access may occur.

Schema inspection, lineage, source SQL and column tracing remain usable without
that consent. Projects with `allow_lossless_integer_widening=false` do not require
value-read consent for their strict widening review; NOT NULL row checks still
require it. `list_projects` reports policy and consent capabilities without paths
or credentials. Model access and source-read consent are different boundaries:
the MCP server never generates a model response. Policy and artifact freshness
are checked again after inspection before returning the tool result.

## Evaluation boundary

The evaluation host reads expected labels and oracle files; the agent runtime does
not. Runtime modules do not import the evaluator or oracle. The provider receives
only the public request and allowlisted tool results. Neither a filesystem nor a
shell tool is available to the model. This is a capability boundary, not an OS
sandbox: trusted Python code and the local user can still read their own files.
Do not add a general-purpose file, shell, SQL or MCP tool without revisiting this
boundary. The evaluator's NOT NULL preparation is applied to disposable copies;
the agent sees the actual prepared constraint via live metadata.

## API and data handling

The API requires a custom local-client header, rejects cross-origin requests and
unknown hosts, has a 64 KiB request-body limit and bounded investigation queue.
No CORS access is granted. Set `DCMA_TOKEN` for optional bearer-token protection;
the UI holds it only in memory, not local storage. Same-machine processes and
extensions with local access remain within the prototype's trust boundary.

The UI renders model and SQL content with `textContent`, never HTML injection.
A restrictive content-security policy blocks external scripts and framing. The
browser cannot register arbitrary connections or browse server paths. Configure
project roots, model scope, credentials and artifact locations on the server.

SQL and schema metadata may be commercially sensitive. Web LLM runs require
consent; CLI LLM selection opts in to transmission. Credentials and raw data rows
are not exposed by tools. Profiles contain counts; value checks expose Boolean
comparison facts rather than customer result rows. Do not embed secrets or
personal records in SQL comments or dbt artifacts. API response storage is disabled
for model calls, but provider-side data policies still apply.

SQLite run history contains requests, assessments, SQL citations and progress
events under `.runs/application/`; these are ignored by Git but still sensitive
local files. There is no automatic retention cleanup or at-rest encryption.
Restarted queued/running jobs are marked interrupted, not falsely completed or
silently retried. Run one server process per history database. This release does
not resume midway through model calls.

## Reliability limits

SQL tracing supports consumed projections, CTE aliases, joins, filters, grouping,
ordering, aggregates, named-window controls and targeted cardinality dependencies
through DISTINCT/GROUP BY ALL/derived COUNT where relations can be qualified.
Static single-value UNPIVOT requires explicit input columns. Ordinary pivots,
dynamic/multi-value unpivoting, arbitrary UDFs, correlated queries, unsupported
set operations, subquery/parameter LIMIT/OFFSET and ambiguous physical identities
remain unknown. Schema binding accepts only narrow bounded literal integer/date
generators, not general recursive or source-dependent recursion. A model known to be independent of the source
need not have its unrelated SQL expanded. These rules do not establish complete
column-level lineage across arbitrary SQL dialects.

The default project policy can accept only supported lossless signed integer
widening after completed output-schema and current-value checks. Strict-output
projects can opt out. Current equality does not establish future values, decimal
conversion safety, external fixed-type acceptance or migration approval.
A bounded null-free sample does not prove that NOT NULL can be applied; a missing
or incomplete source predicate requires review. An existing source NULL blocks
the constraint even when all scoped models are independently compatible. Source
data, constraints, ingestion behavior and unknown downstream consumers can change.
Validated citations prove authenticity, not the truth of a causal explanation.
The LLM selects source-line citation IDs rather than writing quotes or file paths;
the application attaches exact original lines and graph paths. Unknown IDs are
rejected, with at most one repair. This prevents copied-quote/line-number errors
but does not prevent a model choosing a real yet irrelevant line.
Final LLM classifications must match the mechanical rules. A conflict triggers
bounded repair and then rejects the report. Unsupported mechanical cases remain
unknown; the model cannot upgrade them to safe by inventing an unperformed check.
The LLM's role is evidence selection and explanation within these boundaries.
An initial unguarded development run returned only 3/12 fully correct assessments
and six false-safe model findings, despite valid citations. That experiment is
preserved separately from guarded results. Authentic evidence is not sufficient
to trust unconstrained model conclusions.

LLM calls have timeouts, output limits, context limits, tool-call/turn limits and
bounded validation repair. Token and elapsed-time budgets are checked between
operations; a single in-flight call can cross an aggregate budget before returning.
They are not billing-system hard spend caps. Failed runs can incur cost. The
application never performs an actual customer migration.
