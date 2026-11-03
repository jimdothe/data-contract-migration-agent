"""Real verifier/SQLite/API/CLI integration with offline providers only.

The tiny database and literal questions are software fixtures, not benchmark
questions, labels, or a generated evaluation dataset. No model transport runs.
"""

from __future__ import annotations

import copy
import json
import sqlite3
import sys
import time

import pytest
from fastapi.testclient import TestClient

from dcma.nlq import api, cli, embeddings, providers
from dcma.nlq.agent import Budget, Decision, OpenAIProvider, ProviderError, SQLPlan
from dcma.nlq.contracts import QueryRequest, QueryResult
from dcma.nlq.database import SQLiteDatabase
from dcma.nlq.dataset import BirdDataset
from dcma.nlq.verified import run_verified_query, validate_verification_options

HEADERS = {"X-DCMA-Client": "1"}


def decision(sql="SELECT COUNT(*) AS n FROM records", *, outputs=None):
    return Decision(
        action="finish",
        table=None,
        column=None,
        value=None,
        sql=sql,
        limit=None,
        explanation="Software fixture only; execution is not semantic verification.",
        assumptions=["Untrusted <software-fixture assumption>"],
        plan=SQLPlan(
            outputs=outputs or ["n"],
            tables=["records"],
            joins=[],
            filters=[],
            group_by=[],
            grain="One scalar row",
            ordering=[],
            numeric_rules=[],
            null_handling="COUNT(*) includes each record",
        ),
    )


class OfflineProvider:
    model = "offline-software-fixture"
    provider_name = "custom"

    def __init__(self, decisions=None):
        self.decisions = iter(decisions) if decisions is not None else None
        self.input_tokens = self.output_tokens = self.usage_unavailable_calls = 0
        self.messages, self.limits = [], []

    def estimate_input_tokens(self, _messages):
        return 128  # Controlled software reservation, not measured model tokenization.

    def decide(self, messages, *, max_output_tokens, timeout_seconds):
        self.messages.append(copy.deepcopy(messages))
        self.limits.append((max_output_tokens, timeout_seconds))
        self.input_tokens += 80
        self.output_tokens += 20
        value = next(self.decisions) if self.decisions is not None else decision()
        if isinstance(value, Exception):
            self.usage_unavailable_calls += 1
            raise value
        return value


@pytest.fixture(autouse=True)
def offline_environment(monkeypatch):
    for variable in (
        "NLQ_WORKFLOW",
        "NLQ_GROUNDING",
        "NLQ_PROVIDER",
        "DCMA_TOKEN",
        "OLLAMA_HOST",
        "VERIFIED_CANDIDATE_COUNT",
        "VERIFIED_CONTEXT_MODE",
        "VERIFIED_SEMANTIC_POLICY",
        "VERIFIED_VALUE_PROBE_LIMIT",
        "RAG_RETRIEVAL_BACKEND",
        "RAG_EMBEDDING_MODEL",
        "RAG_RETRIEVAL_TOP_K",
        "RAG_RETRIEVAL_MAX_BYTES",
        "NLQ_RESPONSE_MODE",
        "OLLAMA_THINK",
        "NLQ_MAX_REQUEST_SECONDS",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(
        providers, "_request_json", lambda *_a, **_kw: pytest.fail("No model transport")
    )
    monkeypatch.setattr(
        BirdDataset, "rows", lambda _self: pytest.fail("No benchmark or gold access")
    )


@pytest.fixture
def database(tmp_path):
    filename = tmp_path / "software-fixture.sqlite"
    with sqlite3.connect(filename) as connection:
        connection.execute("CREATE TABLE records (id INTEGER PRIMARY KEY, label TEXT)")
        connection.executemany("INSERT INTO records VALUES (?, ?)", [(1, "alpha"), (2, "beta")])
    return SQLiteDatabase(filename, max_metadata_bytes=65536)


@pytest.fixture
def query():
    return QueryRequest(database_id="fixture", question="How many records are there?")


@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("context", ["full", "rag"])
def test_real_verified_candidates_share_usage_tools_turns_and_public_inputs(
    database, query, count, context
):
    provider = OfflineProvider()
    budget = Budget(
        max_tokens=900,
        max_output_tokens=100,
        max_turns=6,
        max_tool_calls=32,
        max_seconds=10,
        max_request_seconds=5,
        max_repairs=0,
    )
    result = run_verified_query(
        database,
        query,
        provider=provider,
        budget=budget,
        verification_options={"candidate_count": count, "context_mode": context},
    )
    QueryResult.model_validate(result)
    assert result["status"] == "completed", result
    assert result["execution"]["rows"] == [[2]]
    metrics = result["metrics"]
    assert metrics["workflow"] == "verified" and metrics["correctness_verified"] is False
    assert metrics["input_tokens"] == provider.input_tokens == 80 * count
    assert metrics["output_tokens"] == provider.output_tokens == 20 * count
    assert metrics["total_inference_tokens"] == 100 * count <= budget.max_tokens
    assert metrics["turns"] == count <= budget.max_turns
    assert metrics["tool_calls"] <= budget.max_tool_calls
    assert len(provider.messages) == count
    assert all(output == 100 and 0 < timeout <= 5 for output, timeout in provider.limits)
    review = metrics["semantic_review"]
    assert review["candidate_count_requested"] == count
    assert review["pool_integrity_valid"] is True
    assert review["candidates_generated"] == count and review["pool_complete"] is True
    assert review["semantic_correctness_verified"] is False
    assert len(review["candidates"]) == count
    assert review["selected_candidate_id"] == 0
    assert metrics["embedding_calls"] == 0
    for messages in provider.messages:
        payloads = [
            json.loads(message["content"]) for message in messages if message["role"] == "user"
        ]
        public = next(
            payload["untrusted_request"] for payload in payloads if "untrusted_request" in payload
        )
        assert public == query.model_dump()
        assert set(public) == {"database_id", "question", "evidence"}
    if count == 3:
        assert (
            review["unique_candidates"] == 1
        )  # Correlated repeated SQL is not independent support.


def test_total_turn_cap_is_not_multiplied_by_candidate_count(database, query):
    provider = OfflineProvider()
    result = run_verified_query(
        database,
        query,
        provider=provider,
        budget=Budget(max_turns=2, max_repairs=0),
        verification_options={"candidate_count": 3},
    )
    assert len(provider.messages) == result["metrics"]["turns"] == 2
    assert result["metrics"]["semantic_review"]["pool_complete"] is False
    assert result["metrics"]["semantic_review"]["candidates_attempted"] == 2


def test_total_tool_cap_is_not_multiplied_by_candidate_count(database, query):
    result = run_verified_query(
        database,
        query,
        provider=OfflineProvider(),
        budget=Budget(max_tool_calls=10, max_repairs=0),
        verification_options={"candidate_count": 3},
    )
    assert result["metrics"]["tool_calls"] <= 10
    assert sum(event["kind"] == "tool_started" for event in result["trace"]) <= 10


def test_insufficient_total_token_reservation_makes_no_provider_call(database, query):
    provider = OfflineProvider()
    result = run_verified_query(
        database,
        query,
        provider=provider,
        budget=Budget(max_tokens=200, max_output_tokens=100, max_repairs=0),
    )
    assert result["status"] == "failed" and "budget" in result["error"].lower()
    assert provider.messages == []
    assert result["metrics"]["input_tokens"] == result["metrics"]["output_tokens"] == 0


def test_all_technical_failures_are_failed_not_semantic_abstentions(database, query):
    provider = OfflineProvider([decision("SELECT nonexistent FROM records")] * 3)
    result = run_verified_query(
        database,
        query,
        provider=provider,
        budget=Budget(max_repairs=0),
        verification_options={"candidate_count": 3},
    )
    assert result["status"] == "failed"
    assert result["error"] == "UNKNOWN_COLUMN"
    assert all(
        candidate["status"] == "failed"
        for candidate in result["metrics"]["semantic_review"]["candidates"]
    )


def test_verification_does_not_expand_read_only_authority(database, query):
    result = run_verified_query(
        database,
        query,
        provider=OfflineProvider([decision("DROP TABLE records")]),
        budget=Budget(max_repairs=0),
    )
    assert result["status"] == "failed" and result["execution"] is None
    assert database.execute("SELECT COUNT(*) FROM records")["rows"] == [[2]]


def test_automatic_value_probe_limit_is_shared_across_candidates(database):
    provider = OfflineProvider(
        [
            decision("SELECT label FROM records WHERE label = 'alpha'", outputs=["label"]),
            decision("SELECT label FROM records WHERE label = 'beta'", outputs=["label"]),
            decision("SELECT label FROM records WHERE label = 'missing'", outputs=["label"]),
        ]
    )
    result = run_verified_query(
        database,
        QueryRequest(database_id="fixture", question="List record labels."),
        provider=provider,
        budget=Budget(max_repairs=0),
        verification_options={"candidate_count": 3, "value_probe_limit": 2},
    )
    review = result["metrics"]["semantic_review"]
    assert len(review["value_probes"]) == 2
    assert (
        sum(
            event["kind"] == "tool_started" and event.get("tool") == "lookup_values"
            for event in result["trace"]
        )
        == 2
    )


def test_value_grounding_reuses_model_observation_without_losing_case_conflict(database):
    lookup = Decision(
        action="lookup_values",
        table="records",
        column="label",
        value="ALPHA",
        limit=5,
        sql=None,
        plan=None,
        explanation="Inspect a literal spelling.",
        assumptions=[],
    )
    provider = OfflineProvider(
        [lookup, decision("SELECT label FROM records WHERE label = 'ALPHA'", outputs=["label"])]
    )
    result = run_verified_query(
        database,
        QueryRequest(database_id="fixture", question="Find records with the label ALPHA."),
        provider=provider,
        budget=Budget(max_repairs=0),
    )
    assert result["status"] == "completed", result
    review = result["metrics"]["semantic_review"]
    assert any(issue["code"] == "LITERAL_CASE_MISMATCH" for issue in review["issues"])
    assert review["review_required"] is True
    assert review["value_probes"][0]["matches"] == 1
    assert review["value_probes"][0]["match_mode"] == "casefold"


def test_implicit_nocase_column_is_not_rejected_for_binary_lookup_mismatch(tmp_path):
    filename = tmp_path / "nocase-software-fixture.sqlite"
    with sqlite3.connect(filename) as connection:
        connection.execute("CREATE TABLE records (label TEXT COLLATE NOCASE)")
        connection.execute("INSERT INTO records VALUES ('Alpha')")
    result = run_verified_query(
        SQLiteDatabase(filename),
        QueryRequest(database_id="fixture", question="Find records with the label alpha."),
        provider=OfflineProvider(
            [decision("SELECT label FROM records WHERE label = 'alpha'", outputs=["label"])]
        ),
        budget=Budget(max_repairs=0),
    )
    assert result["status"] == "completed", result
    assert result["execution"]["rows"] == [["Alpha"]]
    assert any(
        issue["code"] == "LITERAL_CASE_MISMATCH" and issue["severity"] == "needs_review"
        for issue in result["metrics"]["semantic_review"]["issues"]
    )


@pytest.mark.parametrize("changing", [False, True])
def test_each_hybrid_candidate_retains_embedding_identity_and_drift_fails_closed(
    database, query, monkeypatch, changing
):
    created = []

    class OfflineEmbedding:
        def __init__(self, digest):
            self.input_tokens = self.requests = self.usage_unavailable_calls = 0
            self.metadata = {
                "provider": "software-fixture",
                "model": "offline-embedding-fixture",
                "model_digest": digest,
                "ollama_version": "offline-fixture",
            }

        def set_token_budget(self, value):
            assert type(value) is int and value > 0

        def embed(self, texts, *, timeout_seconds):
            assert timeout_seconds > 0 and all(isinstance(text, str) for text in texts)
            self.input_tokens += len(texts)
            self.requests += 1
            return [[float(len(text) % 3 + 1), 1.0] for text in texts]

    def factory(options):
        assert options["backend"] == "hybrid"
        digest = "b" * 64 if changing and created else "a" * 64
        provider = OfflineEmbedding(digest)
        created.append(provider)
        return provider

    monkeypatch.setattr(embeddings, "create_embedding_provider", factory)
    result = run_verified_query(
        database,
        query,
        provider=OfflineProvider(),
        verification_options={"candidate_count": 3, "context_mode": "rag"},
        retrieval_options={"backend": "hybrid", "embedding_model": "offline-embedding-fixture"},
    )
    review = result["metrics"]["semantic_review"]
    if changing:
        assert result["status"] == "failed" and result["error"] == "EMBEDDING_IDENTITY_CHANGED"
        assert review["selected_candidate_id"] is None
        assert len(created) == 2
    else:
        assert result["status"] == "completed" and len(created) == 3
    assert result["metrics"]["embedding_calls"] == sum(
        candidate["embedding_calls"] for candidate in review["candidates"]
    )
    assert result["metrics"]["embedding_input_tokens"] == sum(
        candidate["embedding_input_tokens"] for candidate in review["candidates"]
    )
    assert (
        result["metrics"]["total_inference_tokens"]
        == result["metrics"]["input_tokens"]
        + result["metrics"]["output_tokens"]
        + result["metrics"]["embedding_input_tokens"]
    )
    assert all(
        candidate["embedding_metadata"]["model_digest"] for candidate in review["candidates"]
    )


@pytest.mark.parametrize("policy,status", [("enforce", "abstained"), ("audit", "completed")])
def test_actual_requirement_contradiction_enforces_abstention_or_audits(database, policy, status):
    request = QueryRequest(database_id="fixture", question="Return exactly two columns.")
    result = run_verified_query(
        database,
        request,
        provider=OfflineProvider(),
        budget=Budget(max_repairs=0),
        verification_options={"semantic_policy": policy},
    )
    assert result["status"] == status
    review = result["metrics"]["semantic_review"]
    assert any(issue["severity"] == "contradiction" for issue in review["issues"])
    assert review["review_required"] is True
    assert review["semantic_correctness_verified"] is False
    assert (result["execution"] is not None) is (policy == "audit")


def test_failed_duplicate_does_not_disqualify_later_eligible_plan(database, query):
    # Identical SQL can accompany an invalid first plan and a valid later plan.
    provider = OfflineProvider([decision(outputs=["n", "spurious"]), decision(), decision()])
    result = run_verified_query(
        database,
        query,
        provider=provider,
        budget=Budget(max_repairs=0),
        verification_options={"candidate_count": 3},
    )
    assert result["status"] == "completed", result
    assert result["execution"]["rows"] == [[2]]
    assert result["metrics"]["semantic_review"]["selected_candidate_id"] == 1


def test_unknown_usage_stops_pool_and_invalidates_prior_candidate_selection(database, query):
    provider = OfflineProvider([decision(), ProviderError("Fixture transport failed")])
    result = run_verified_query(
        database,
        query,
        provider=provider,
        verification_options={"candidate_count": 3},
        budget=Budget(max_repairs=0),
    )
    assert result["status"] == "failed" and result["error"] == "USAGE_UNAVAILABLE"
    assert result["metrics"]["usage_unavailable_calls"] == 1
    assert result["metrics"]["semantic_review"]["selected_candidate_id"] is None
    assert result["metrics"]["semantic_review"]["pool_integrity_valid"] is False
    assert result["metrics"]["semantic_review"]["candidates"][0]["eligible"] is True
    assert len(provider.messages) == 2
    assert result["sql"] is None


def test_native_openai_provider_identity_uses_the_real_class_fallback(database, query):
    class OfflineOpenAI(OpenAIProvider):
        model = "offline-openai-software-fixture"

        def __init__(self):
            OfflineProvider.__init__(self)

        decide = OfflineProvider.decide
        estimate_input_tokens = OfflineProvider.estimate_input_tokens

    provider = OfflineOpenAI()
    # Construction deliberately bypasses the real API client, but preserves its
    # class identity and absence of a provider_name attribute.
    result = run_verified_query(database, query, provider=provider)
    assert result["status"] == "completed"
    assert result["metrics"]["provider"] == "openai"


def test_real_verified_api_and_history_expose_review_without_model_services(
    database, monkeypatch, tmp_path
):
    monkeypatch.setenv("NLQ_WORKFLOW", "verified")
    providers_created = []

    def factory():
        provider = OfflineProvider()
        providers_created.append(provider)
        return provider

    with TestClient(
        api.create_app(
            databases={"fixture": database},
            store_path=tmp_path / "history.sqlite",
            provider_factory=factory,
        )
    ) as client:
        state = client.get("/api/databases", headers=HEADERS).json()
        assert state["verification_settings"] == validate_verification_options()
        assert providers_created == []
        body = {
            "request": {"database_id": "fixture", "question": "How many records are there?"},
            "consent_to_model": False,
        }
        assert client.post("/api/queries", headers=HEADERS, json=body).status_code == 422
        assert providers_created == []
        response = client.post(
            "/api/queries", headers=HEADERS, json={**body, "consent_to_model": True}
        )
        assert response.status_code == 202
        for _ in range(100):
            job = client.get("/api/queries/" + response.json()["id"], headers=HEADERS).json()
            if job["status"] not in {"queued", "running"}:
                break
            time.sleep(0.01)
        assert job["status"] == "completed", job
        assert job["result"]["execution"]["rows"] == [[2]]
        assert job["result"]["metrics"]["semantic_review"]["semantic_correctness_verified"] is False
        history = client.get("/api/history", headers=HEADERS).json()["queries"]
        assert history[0]["id"] == job["id"]
        assert str(database.path) not in json.dumps(job)


def test_real_verified_cli_renders_result_with_actual_validator(database, monkeypatch, capsys):
    provider = OfflineProvider()
    monkeypatch.setattr(providers, "create_provider", lambda *_a, **_kw: provider)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bird-agent",
            "query",
            "--database",
            str(database.path),
            "--database-id",
            "fixture",
            "--question",
            "How many records are there?",
            "--model",
            "offline-fixture",
            "--workflow",
            "verified",
            "--allow-model-calls",
        ],
    )
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "completed" and result["execution"]["rows"] == [[2]]
    assert result["metrics"]["verification_options"] == validate_verification_options()
    assert result["metrics"]["correctness_verified"] is False


@pytest.mark.parametrize(
    "options",
    [
        {"candidate_count": True},
        {"candidate_count": 2},
        {"context_mode": "other"},
        {"value_probe_limit": -1},
        {"semantic_policy": "trust"},
    ],
)
def test_actual_invalid_configuration_fails_before_provider_or_database(database, query, options):
    provider = OfflineProvider()
    with pytest.raises((TypeError, ValueError)):
        run_verified_query(database, query, provider=provider, verification_options=options)
    assert provider.messages == []


@pytest.mark.parametrize(
    "settings",
    [
        {"NLQ_RESPONSE_MODE": "secret-invalid-mode"},
        {"NLQ_RESPONSE_MODE": ""},
        {"OLLAMA_THINK": "1"},
        {"NLQ_MAX_REQUEST_SECONDS": "NaN"},
        {"NLQ_MAX_REQUEST_SECONDS": "inf"},
        {"NLQ_MAX_REQUEST_SECONDS": "91"},
        {"NLQ_MAX_REQUEST_SECONDS": "0"},
        {"NLQ_PROVIDER": "openai", "NLQ_RESPONSE_MODE": "sql_only"},
        {"NLQ_WORKFLOW": "legacy", "NLQ_RESPONSE_MODE": "sql_only"},
        {"NLQ_PROVIDER": "openai", "OLLAMA_THINK": "true"},
    ],
)
def test_server_profiles_fail_closed_without_provider_construction(
    database, monkeypatch, tmp_path, settings
):
    monkeypatch.setenv("NLQ_WORKFLOW", "verified")
    monkeypatch.setenv("NLQ_PROVIDER", "ollama")
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    with TestClient(
        api.create_app(
            databases={"fixture": database},
            store_path=tmp_path / "profile.sqlite",
            provider_factory=lambda: pytest.fail("No provider construction for invalid profile"),
        )
    ) as client:
        state = client.get("/api/databases", headers=HEADERS).json()
        assert state["llm_configured"] is False
        assert "secret-invalid" not in json.dumps(state)
        body = {
            "request": {"database_id": "fixture", "question": "How many records are there?"},
            "consent_to_model": True,
        }
        assert client.post("/api/queries", headers=HEADERS, json=body).status_code == 422


def test_api_sql_only_profile_is_local_lazy_and_records_real_request_cap(
    database, monkeypatch, tmp_path
):
    from dcma.nlq import sql_provider

    monkeypatch.setenv("NLQ_WORKFLOW", "verified")
    monkeypatch.setenv("NLQ_PROVIDER", "ollama")
    monkeypatch.setenv("NLQ_RESPONSE_MODE", "sql_only")
    monkeypatch.setenv("OLLAMA_THINK", "true")
    monkeypatch.setenv("NLQ_MAX_REQUEST_SECONDS", "90")
    provider, constructors = OfflineProvider(), []
    monkeypatch.setattr(
        sql_provider,
        "SQLOnlyOllamaProvider",
        lambda *a, **kw: constructors.append((a, kw)) or provider,
    )
    monkeypatch.setattr(api, "create_provider", lambda **kw: pytest.fail("No Decision fallback"))
    with TestClient(
        api.create_app(databases={"fixture": database}, store_path=tmp_path / "sql-only.sqlite")
    ) as client:
        state = client.get("/api/databases", headers=HEADERS).json()
        assert state["llm_configured"] is True and constructors == []
        assert state["model_settings"]["response_mode"] == "sql_only"
        assert state["model_settings"]["think"] is True
        assert state["model_settings"]["max_request_seconds"] == 90
        body = {
            "request": {"database_id": "fixture", "question": "How many records are there?"},
            "consent_to_model": False,
        }
        assert client.post("/api/queries", headers=HEADERS, json=body).status_code == 422
        assert constructors == []
        response = client.post(
            "/api/queries", headers=HEADERS, json={**body, "consent_to_model": True}
        )
        for _ in range(100):
            job = client.get("/api/queries/" + response.json()["id"], headers=HEADERS).json()
            if job["status"] not in {"queued", "running"}:
                break
            time.sleep(0.01)
        assert job["status"] == "completed", job
        assert constructors == [(("qwen3:8b",), {"think": True})]
        assert job["result"]["metrics"]["execution_profile"] == {
            "response_mode": "sql_only",
            "think": True,
            "max_request_seconds": 90,
        }
        assert 89 < provider.limits[0][1] <= 90


def test_cli_sql_only_profile_attests_and_never_falls_back(database, monkeypatch, capsys):
    from dcma.nlq import sql_provider

    provider, constructors = OfflineProvider(), []
    metadata = {"model_digest": "offline-fixture"}
    monkeypatch.setattr(providers, "ollama_model_metadata", lambda *a, **kw: metadata)
    monkeypatch.setattr(
        providers, "create_provider", lambda *a, **kw: pytest.fail("No Decision fallback")
    )
    monkeypatch.setattr(
        sql_provider,
        "SQLOnlyOllamaProvider",
        lambda *a, **kw: constructors.append((a, kw)) or provider,
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bird-agent",
            "query",
            "--database",
            str(database.path),
            "--question",
            "How many records are there?",
            "--provider",
            "ollama",
            "--model",
            "offline-fixture",
            "--workflow",
            "verified",
            "--response-mode",
            "sql_only",
            "--think",
            "--max-request-seconds",
            "90",
            "--allow-model-calls",
        ],
    )
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "completed"
    assert constructors == [
        (
            ("offline-fixture",),
            {"host": None, "num_ctx": 40960, "expected_metadata": metadata, "think": True},
        )
    ]
    assert result["metrics"]["execution_profile"]["max_request_seconds"] == 90
    assert 89 < provider.limits[0][1] <= 90


@pytest.mark.parametrize(
    "arguments",
    [
        ["--response-mode", "sql_only"],
        ["--provider", "ollama", "--response-mode", "sql_only"],
        ["--workflow", "verified", "--max-request-seconds", "91"],
        ["--workflow", "verified", "--max-request-seconds", "NaN"],
    ],
)
def test_cli_rejects_invalid_sql_only_or_deadline_before_opening_data(
    database, monkeypatch, arguments
):
    monkeypatch.setattr(
        providers, "create_provider", lambda *a, **kw: pytest.fail("No provider work")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bird-agent",
            "query",
            "--database",
            str(database.path),
            "--question",
            "Software fixture",
            "--model",
            "fixture",
            "--allow-model-calls",
            *arguments,
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


def test_direct_benchmark_sql_only_is_explicitly_deferred_before_attestation(monkeypatch, capsys):
    monkeypatch.setattr(
        providers, "ollama_model_metadata", lambda *a, **kw: pytest.fail("No attestation")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "bird-agent",
            "benchmark",
            "--provider",
            "ollama",
            "--model",
            "fixture",
            "--workflow",
            "verified",
            "--response-mode",
            "sql_only",
            "--allow-model-calls",
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "run_verified_experiments.py" in capsys.readouterr().err


def test_result_agreement_is_not_outvoted_by_generic_literal_advisories(database):
    # Software regression: two independent filtered formulations agree, while
    # the unfiltered answer merely avoids a literal-applicability advisory.
    provider = OfflineProvider(
        [
            decision(),
            decision("SELECT COUNT(*) AS n FROM records WHERE label='alpha'"),
            decision("SELECT SUM(CASE WHEN label='alpha' THEN 1 ELSE 0 END) AS n FROM records"),
        ]
    )
    result = run_verified_query(
        database,
        QueryRequest(database_id="fixture", question="How many records have label alpha?"),
        provider=provider,
        budget=Budget(max_repairs=0),
        verification_options={"candidate_count": 3},
    )
    review = result["metrics"]["semantic_review"]
    assert result["status"] == "completed" and result["execution"]["rows"] == [[1]]
    assert review["selected_candidate_id"] == 1
    assert review["candidates"][0]["issues"] == []
    assert all(
        any(issue["code"] == "LITERAL_VALUES_UNVERIFIED" for issue in candidate["issues"])
        for candidate in review["candidates"][1:]
    )
    assert review["value_probes"][0]["match_mode"] == "exact"
    assert "not calibrated risk scores" in review["selection_limitations"]


def test_equal_result_support_uses_stable_order_not_advisory_count(database):
    provider = OfflineProvider(
        [
            decision("SELECT COUNT(*) AS n FROM records WHERE label='alpha'"),
            decision(),
            decision("SELECT COUNT(*) AS n FROM records WHERE label='missing'"),
        ]
    )
    result = run_verified_query(
        database,
        QueryRequest(database_id="fixture", question="How many records have label alpha?"),
        provider=provider,
        budget=Budget(max_repairs=0),
        verification_options={"candidate_count": 3},
    )
    review = result["metrics"]["semantic_review"]
    assert len({candidate["result_identity"] for candidate in review["candidates"]}) == 3
    assert review["candidates"][0]["issues"] and not review["candidates"][1]["issues"]
    assert review["selected_candidate_id"] == 0


def test_duplicate_sql_does_not_supply_a_second_agreement_vote(database):
    provider = OfflineProvider(
        [
            decision("SELECT COUNT(*) AS n FROM records WHERE label='alpha'"),
            decision(),
            decision(),
        ]
    )
    result = run_verified_query(
        database,
        QueryRequest(database_id="fixture", question="How many records have label alpha?"),
        provider=provider,
        budget=Budget(max_repairs=0),
        verification_options={"candidate_count": 3},
    )
    review = result["metrics"]["semantic_review"]
    assert review["candidates"][2]["duplicate_of"] == 1
    assert review["candidates"][0]["result_identity"] != review["candidates"][1]["result_identity"]
    assert review["selected_candidate_id"] == 0


def test_identical_truncated_previews_never_supply_result_agreement(database):
    limited_database = SQLiteDatabase(database.path, max_rows=1, max_metadata_bytes=65536)
    provider = OfflineProvider(
        [
            decision("SELECT 7 AS n FROM records LIMIT 1"),
            decision("SELECT id AS n FROM records ORDER BY id"),
            decision("SELECT id+0 AS n FROM records ORDER BY id"),
        ]
    )
    result = run_verified_query(
        limited_database,
        QueryRequest(database_id="fixture", question="Inspect the records."),
        provider=provider,
        budget=Budget(max_repairs=0),
        verification_options={"candidate_count": 3},
    )
    review = result["metrics"]["semantic_review"]
    assert review["candidates"][0]["result_identity"] is not None
    for candidate in review["candidates"][1:]:
        assert candidate["execution_summary"]["truncated"] is True
        assert candidate["result_identity"] is None
    assert review["selected_candidate_id"] == 0


def test_explicit_contradiction_precedes_agreement_in_audit_selection(database):
    provider = OfflineProvider(
        [
            decision("SELECT 1 AS a, 2 AS b FROM records LIMIT 1", outputs=["a", "b"]),
            decision(),
            decision("SELECT COUNT(id) AS n FROM records"),
        ]
    )
    result = run_verified_query(
        database,
        QueryRequest(database_id="fixture", question="Return exactly two columns."),
        provider=provider,
        budget=Budget(max_repairs=0),
        verification_options={"candidate_count": 3, "semantic_policy": "audit"},
    )
    review = result["metrics"]["semantic_review"]
    assert review["selected_candidate_id"] == 0
    assert review["candidates"][1]["result_identity"] == review["candidates"][2]["result_identity"]
    assert all(
        any(issue["severity"] == "contradiction" for issue in candidate["issues"])
        for candidate in review["candidates"][1:]
    )


@pytest.mark.parametrize("drift_slot", [1, 2])
def test_model_identity_failure_invalidates_prior_winner_even_in_final_slot(
    database, query, drift_slot
):
    class IdentityFailureProvider(OfflineProvider):
        integrity_failed = False

        def decide(self, messages, *, max_output_tokens, timeout_seconds):
            if len(self.messages) == drift_slot:
                # Attestation fails before inference, so no unknown-usage flag
                # and no subsequent question/factory invocation can save us.
                self.integrity_failed = True
                raise ProviderError("Software fixture model identity changed")
            return super().decide(
                messages,
                max_output_tokens=max_output_tokens,
                timeout_seconds=timeout_seconds,
            )

    provider = IdentityFailureProvider()
    result = run_verified_query(
        database,
        query,
        provider=provider,
        budget=Budget(max_repairs=0),
        verification_options={"candidate_count": 3},
    )
    review = result["metrics"]["semantic_review"]
    assert result["status"] == "failed" and result["error"] == "MODEL_IDENTITY_CHANGED"
    assert result["metrics"]["usage_unavailable_calls"] == 0
    assert review["candidates"][0]["eligible"] is True
    assert review["candidates_attempted"] == drift_slot + 1
    assert review["pool_integrity_valid"] is False
    assert review["selected_candidate_id"] is None
    assert result["sql"] is None and result["execution"] is None
