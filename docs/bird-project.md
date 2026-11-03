# BIRD SQL Agent: architecture and evaluation

## Product scope

This is the preserved auxiliary analytics experiment. The primary product is now
the [migration-risk workflow](migration-workflow.md); do not use BIRD SQL-answer
scores as migration-risk evidence.

Read-only natural-language analytics over explicitly registered SQLite files.
The workflow returns final SQL, a bounded result preview, assumptions, runtime
trace and usage. It does not execute migrations or claim dbt lineage. The old
migration implementation and result files are preserved, not relabeled as BIRD.

## Boundaries

```text
Question + permitted evidence + registered database
  -> single-pass baseline OR bounded inspection/SQL-repair workflow
  -> SQLite parser gate + read-only URI + engine authorizer + deadlines
  -> SQL + bounded preview + trace (executed, not necessarily correct)

Evaluator only: pinned BIRD reference SQL + complete results
  -> pinned publisher strict EX comparison + per-question outcome report
```

`src/dcma/nlq/` is independent of legacy dbt workspaces. No solver tool reads the
dataset directory, arbitrary files, shell, network, references or credentials.
This is logical tool/input isolation in a trusted application process, not a
claim that reference files are protected from arbitrary local code execution.

## Data provenance

`benchmarks/bird-mini-dev.lock.json` binds the Hugging Face revision, annotation
SHA256, schemas and evaluator source. Eleven versioned publisher OCI image
manifests bind the final seed layers. The downloader verifies the manifest/layer
digests and extracts one named regular SQLite member, never unpacking arbitrary
paths, executing container code or copying reference query results into tables.
The acquisition records individual database SHA256 values and checks them before
evaluation. Dataset question IDs, wording, evidence, difficulty and gold SQL are
unchanged. Only connection config, provenance and run reports are project output.

The upstream data contains 500 aligned questions across dialects. SQLite is the
only implemented analytics adapter in this release. No generated dbt models,
schema mutations, question paraphrases, training augmentation or new gold labels.

## Agent and baseline

- `single_pass`: inspect complete schema, one structured model generation, execute
  once. No exploration/repair generation. This is our schema-grounded baseline,
  not an assertion of byte-identical reproduction of the publisher's baseline prompt.
- `agent`: inspect schema, optionally retrieve bounded sample values, try SQL and
  repair within fixed turns/tool/token/time/context limits. Final SQL is independently
  executed by the database layer; model assertions cannot bypass safety.
- OpenAI provider: explicit model selection, Responses structured outputs, no implicit
  retries, no provider-side response storage requested (`store=False`). This flag
  does not itself establish zero data retention. Refusals, incomplete output,
  unavailable usage and budget stops are reported as failures/abstentions.
  Integration follows [OpenAI's structured-output documentation](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=responses).
- Local provider: `NLQ_PROVIDER=ollama`, `OLLAMA_MODEL=qwen3:8b`, and
  `OLLAMA_HOST=http://127.0.0.1:11434` select local inference without an OpenAI key.
  Requests use the local model's structured-output interface through a loopback
  HTTP endpoint. Host validation prevents arbitrary remote endpoints; it cannot
  establish that a custom local server does not forward requests elsewhere.
  Run only a trusted local service and a locally installed model. The web app
  reports configured provider/model without probing the endpoint at startup;
  connection/model failures are reported when a consented run starts, without
  returning raw exception messages or host credentials. A configured provider is
  not a tested model, an accuracy measurement, or a guarantee of fast execution.
- Model output explanations describe approach and assumptions, not hidden chain
  of thought. SQL execution success is not semantic verification.

## Evaluation protocol

1. Pin the exact annotations, database bytes, evaluator and software lockfile.
2. Verify all reference queries execute against those files; this tests environment
   readiness, NOT agent quality. A missing/changed database fails validation.
3. Choose model and explicit budgets. Record any question exposure while debugging.
4. Compare single-pass and tool-using runs on the same IDs/revision; store strategy,
   provider, model, model settings, budgets, SQL, trace, elapsed time and available
   tokens, including failures. Hold the provider/model/settings fixed when
   attributing any difference to the agent workflow.
5. Compare complete result sets with upstream `calculate_ex`. No SQL string
   matching, float tolerances, row caps or rewritten LIMIT clauses in scoring.
6. Missing/rejected/failed predictions count incorrect. Reference/worker resource
   failures invalidate the evaluation instead of dropping questions. No partial
   preview is ever compared as if it were complete.
7. Report total denominator and breakdown by database/difficulty, failures, latency,
   and usage. Do not compare with old migration classification scores.

Strict EX ignores row order and duplicate multiplicity, so it is not proof of full
SQL semantic equivalence or correctness on arbitrary future database contents.
The execution harness adds explicit resource limits; results are local
EX-compatible measurements, not an official leaderboard submission. BIRD Mini-Dev
is public development data, not a private blind test. Do not fine-tune on it and
then describe that score as unseen generalization. An agent improvement remains
unmeasured until both model runs actually complete.

## Threat model and remaining deployment work

Untrusted questions, evidence, SQL identifiers, comments and returned values may
contain prompt injection. The model has no shell/files/network tools. SQLite
connections disable extension loading, reject non-query SQL, deny unsafe engine
actions, enforce deadlines and cap returned data. Real database files remain
unchanged. Engine safety does not prevent a wrong analytical answer.

The app binds loopback by default and rejects nonlocal CLI hosts, untrusted Host,
cross-origin requests and oversized bodies. Use `DCMA_TOKEN` for a local bearer
token. Two workers/four queued slots bound application concurrency. Local run
history stores questions, evidence, SQL, previews and trace; use only public demo
data unless that persistence is acceptable. Questions/schema/selected values go
to the configured model endpoint only after explicit consent. OpenAI mode can
send them to a hosted provider; Ollama mode addresses a loopback service and
requires no hosted API key. Endpoint operators are trusted, not sandboxed by this
application. The standard SQLite adapter is not a hard total
heap sandbox. Multi-tenant/remote use needs authentication, tenant isolation,
storage retention/deletion controls, secret management and process/container
resource isolation. PostgreSQL/MySQL analytics support is future work.

## Acceptance gates

- Offline: 500 original questions/11 databases verified; all reference SQL executes;
  database hashes unchanged; safety/agent/API/evaluator tests and packaging pass.
- Model evaluation: both baseline and agent evaluated with explicit budgets and
  no reference leakage. **Not run in the offline-first update.**
- Portfolio: reproducible setup, honest demo, architecture/security/evaluation docs,
  retained failures and only measured claims.
