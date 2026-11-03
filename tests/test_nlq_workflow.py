"""Offline workflow mechanics only; invented unit fixtures are not benchmark data."""

import copy
import json
import sqlite3
import sys
from pathlib import Path
from types import ModuleType

import pytest
from pydantic import ValidationError

from dcma.nlq.agent import Budget, ProviderError, SQLPlan
from dcma.nlq.contracts import QueryRequest, QueryResult
from dcma.nlq.workflow import _plan_check, run_grounded_query, run_rag_query


def plan(**changes):
    return {
        "outputs": ["total_amount = SUM(items.amount)"],
        "tables": ["items"],
        "joins": [],
        "filters": [],
        "group_by": [],
        "grain": "One scalar total",
        "ordering": [],
        "numeric_rules": ["Keep integer units"],
        "null_handling": "SUM excludes NULL amounts",
        **changes,
    }


def action(name="finish", **changes):
    return {
        "action": name,
        "table": None,
        "column": None,
        "value": None,
        "sql": "SELECT SUM(amount) FROM items" if name == "finish" else None,
        "limit": None,
        "plan": plan() if name == "finish" else None,
        "explanation": "Return the sum in the recorded units; semantics are not verified.",
        "assumptions": [],
        **changes,
    }


class FakeDatabase:
    path = Path("/private/unit-fixture.sqlite")
    max_result_bytes = 1024

    def __init__(self):
        self.calls = []

    def list_tables(self, *, timeout_seconds=None):
        self.calls.append(("list_tables",))
        return {"tables": [{"name": "items", "type": "table"}, {"name": "groups", "type": "table"}]}

    def describe_table(self, table, *, timeout_seconds=None):
        self.calls.append(("describe_table", table))
        return {
            "table": table,
            "columns": [{"name": "amount" if table == "items" else "id", "type": "INTEGER"}],
            "foreign_keys": [],
        }

    def sample_values(self, table, column, limit=5, *, timeout_seconds=None):
        self.calls.append(("sample_values", table, column))
        if column != "amount":
            raise ValueError("Unknown column. Valid columns: amount")
        return {"table": table, "column": column, "values": [12345], "truncated": False}

    def lookup_values(self, table, column, term, limit=5, *, timeout_seconds=None):
        self.calls.append(("lookup_values", table, column, term))
        return {
            "table": table,
            "column": column,
            "term": term,
            "values": [12345],
            "truncated": False,
        }

    def validate_sql(self, sql, *, timeout_seconds=None):
        self.calls.append(("validate_sql", sql))
        if "wrong" in sql:
            return {
                "valid": False,
                "error_code": "UNKNOWN_COLUMN",
                "error": "no such column: wrong",
                "suggestions": ["amount"],
            }
        return {"valid": True, "error_code": None, "error": None, "suggestions": []}

    def execute(self, sql, *, timeout_seconds=None):
        self.calls.append(("execute_sql", sql))
        if "fail_execution" in sql:
            raise ValueError("Bounded query failed")
        return {"columns": ["total_amount"], "rows": [[3]], "truncated": False, "elapsed_ms": 1}


class FakeProvider:
    model = "offline-unit-fixture-not-benchmark"

    def __init__(self, decisions):
        self.decisions = iter(decisions)
        self.input_tokens = self.output_tokens = self.usage_unavailable_calls = 0
        self.messages = []

    def decide(self, messages, *, max_output_tokens, timeout_seconds):
        self.messages.append(copy.deepcopy(messages))
        self.input_tokens += 40
        self.output_tokens += 30
        value = next(self.decisions)
        if isinstance(value, Exception):
            raise value
        return value


@pytest.fixture
def query():
    return QueryRequest(database_id="unit-fixture", question="What is the total amount?")


def test_equal_complete_grounding_for_single_pass_and_agent(query):
    providers = [FakeProvider([action()]), FakeProvider([action()])]
    for strategy, provider in zip(("single_pass", "agent"), providers, strict=True):
        db = FakeDatabase()
        result = run_grounded_query(db, query, strategy, provider)
        QueryResult.model_validate(result)
        assert result["status"] == "completed"
        assert result["metrics"]["plan"] == plan()
        assert result["metrics"]["workflow"] == "grounded"
        assert result["metrics"]["correctness_verified"] is False
        assert result["metrics"]["tool_calls"] == 5
        assert db.calls[:3] == [
            ("list_tables",),
            ("describe_table", "items"),
            ("describe_table", "groups"),
        ]
    for provider in providers:
        assert any(
            "groups" in message["content"] and "items" in message["content"]
            for message in provider.messages[0]
        )
    assert providers[0].messages[0][:3] == providers[1].messages[0][:3]


def test_history_is_append_only_and_budget_prompt_updates(query):
    provider = FakeProvider(
        [action("sample_values", table="items", column="amount", limit=2), action()]
    )
    result = run_grounded_query(FakeDatabase(), query, provider=provider)
    assert result["status"] == "completed"
    first, second = provider.messages
    assert second[: len(first)] == first
    assert "remaining_reported_tokens" in first[-1]["content"]
    assert "remaining_seconds" in first[-1]["content"]
    assert result["metrics"]["turns"] == 2
    assert "12345" not in json.dumps(result["trace"])  # No sampled cells in traces.


def test_structured_sql_failure_repairs_without_executing_invalid_sql(query):
    provider = FakeProvider([action(sql="SELECT wrong FROM items"), action()])
    db = FakeDatabase()
    result = run_grounded_query(db, query, provider=provider)
    assert result["status"] == "completed"
    assert result["metrics"]["repairs"] == 1
    assert ("execute_sql", "SELECT wrong FROM items") not in db.calls
    assert any(event.get("error_code") == "UNKNOWN_COLUMN" for event in result["trace"])
    assert any("suggestions" in message["content"] for message in provider.messages[1])


def test_single_pass_never_repairs_failed_candidate(query):
    provider = FakeProvider([action(sql="SELECT wrong FROM items"), action()])
    result = run_grounded_query(FakeDatabase(), query, "single_pass", provider)
    assert result["status"] == "failed"
    assert result["metrics"]["turns"] == 1
    assert result["metrics"]["repairs"] == 0


def test_plan_required_and_unknown_tables_rejected_before_sql_compile(query):
    provider = FakeProvider([action(plan=None), action(plan=plan(tables=["secret"])), action()])
    db = FakeDatabase()
    result = run_grounded_query(db, query, provider=provider)
    assert result["status"] == "completed"
    assert result["metrics"]["repairs"] == 2
    assert sum(call[0] == "validate_sql" for call in db.calls) == 1


def test_plan_sql_table_mismatch_is_repairable(query):
    provider = FakeProvider([action(plan=plan(tables=["groups"])), action()])
    result = run_grounded_query(FakeDatabase(), query, provider=provider)
    assert result["status"] == "completed"
    assert any(event.get("error_code") == "PLAN_SQL_TABLE_MISMATCH" for event in result["trace"])


def test_plan_source_check_handles_ctes_and_aliases():
    from dcma.nlq.agent import Decision

    decision = Decision.model_validate(
        action(sql="WITH t AS (SELECT amount FROM items) SELECT SUM(amount) FROM t")
    )
    assert _plan_check(decision, {"items": {}})["valid"] is True


def test_output_arity_mismatch_not_accepted_as_completed(query):
    provider = FakeProvider([action(plan=plan(outputs=["amount", "other"]))])
    result = run_grounded_query(FakeDatabase(), query, "single_pass", provider)
    assert result["status"] == "failed"
    assert result["error"] == "PLAN_OUTPUT_ARITY"


@pytest.mark.parametrize("failed", [True, False])
def test_duplicate_probe_reuses_observation_and_forces_final(query, failed):
    column = "wrong" if failed else "amount"
    probe = action("sample_values", table="items", column=column, limit=2)
    provider = FakeProvider([probe, probe, action()])
    db = FakeDatabase()
    result = run_grounded_query(db, query, provider=provider)
    assert result["status"] == "completed"
    assert sum(call[0] == "sample_values" for call in db.calls) == 1
    assert result["metrics"]["tool_cache_hits"] == 1
    assert result["metrics"]["tool_errors"] == (1 if failed else 0)
    assert "finish_with_typed_plan_or_abstain" in provider.messages[-1][-1]["content"]


def test_exploration_cap_prevents_endless_sampling(query):
    provider = FakeProvider(
        [
            action("sample_values", table="items", column="amount", limit=2),
            action("lookup_values", table="items", column="amount", value="12345", limit=2),
            action("sample_values", table="items", column="amount", limit=1),
        ]
    )
    result = run_grounded_query(FakeDatabase(), query, provider=provider)
    assert result["status"] == "failed"
    assert result["metrics"]["exploration_attempts"] == 2
    assert "Required final" in result["error"]


def test_provider_estimator_is_used_without_modifying_history(query):
    class EstimatedProvider(FakeProvider):
        estimates = 0

        def estimate_input_tokens(self, messages):
            self.estimates += 1
            return 100

    provider = EstimatedProvider([action()])
    result = run_grounded_query(
        FakeDatabase(),
        query,
        provider=provider,
        budget=Budget(max_tokens=3000, max_output_tokens=2400),
    )
    assert result["status"] == "completed"
    assert provider.estimates > 0


def test_no_generation_when_full_final_output_cannot_be_reserved(query):
    provider = FakeProvider([action()])
    result = run_grounded_query(
        FakeDatabase(),
        query,
        provider=provider,
        budget=Budget(max_tokens=100, max_output_tokens=90),
    )
    assert result["status"] == "failed"
    assert provider.messages == []
    assert "full final generation" in result["error"]


def test_last_turn_requires_final_instead_of_probe(query):
    provider = FakeProvider([action("sample_values", table="items", column="amount", limit=2)])
    db = FakeDatabase()
    result = run_grounded_query(db, query, provider=provider, budget=Budget(max_turns=1))
    assert result["status"] == "failed"
    assert not any(call[0] == "sample_values" for call in db.calls)


def test_provider_truncation_is_distinguished_without_leaking_exception(query):
    provider = FakeProvider([ProviderError("Local model response was truncated")])
    result = run_grounded_query(FakeDatabase(), query, provider=provider)
    assert result["error"] == "OUTPUT_TRUNCATED"


def test_provider_explicit_incomplete_code_is_not_misclassified_as_truncation(query):
    class Incomplete(ProviderError):
        code = "INCOMPLETE_RESPONSE"

    result = run_grounded_query(
        FakeDatabase(), query, provider=FakeProvider([Incomplete("generic")])
    )
    assert result["error"] == "INCOMPLETE_RESPONSE"


def test_unknown_usage_fails_closed_before_any_candidate_execution(query):
    class UnknownUsage(FakeProvider):
        def decide(self, *args, **kwargs):
            value = super().decide(*args, **kwargs)
            self.usage_unavailable_calls += 1
            return value

    db = FakeDatabase()
    result = run_grounded_query(db, query, provider=UnknownUsage([action()]))
    assert result["status"] == "failed"
    assert result["error"] == "USAGE_UNAVAILABLE"
    assert not any(call[0] in {"validate_sql", "execute_sql"} for call in db.calls)


def test_unknown_usage_with_malformed_response_never_triggers_another_model_call(query):
    class UnmeteredMalformed(FakeProvider):
        def decide(self, messages, **kwargs):
            self.messages.append(copy.deepcopy(messages))
            self.usage_unavailable_calls += 1
            raise ValueError("malformed response containing private-data")

    provider = UnmeteredMalformed([])
    result = run_grounded_query(FakeDatabase(), query, provider=provider)
    assert result["status"] == "failed"
    assert result["error"] == "USAGE_UNAVAILABLE"
    assert result["metrics"]["turns"] == 1
    assert result["metrics"]["repairs"] == 0
    assert result["metrics"]["usage_unavailable_calls"] == 1
    assert len(provider.messages) == 1
    assert "private-data" not in json.dumps(result)


def test_shared_schema_cannot_be_rediscovered_for_extra_database_calls(query):
    db = FakeDatabase()
    provider = FakeProvider([action("describe_table", table="items"), action()])
    result = run_grounded_query(db, query, provider=provider)
    assert result["status"] == "completed"
    assert sum(call == ("describe_table", "items") for call in db.calls) == 1
    assert result["metrics"]["tool_cache_hits"] == 1


def test_trace_strips_terminal_controls_without_changing_sql_sent_to_database(query):
    sql = "SELECT SUM(amount) FROM items -- \x1b[31mred\x1b[0m"
    db = FakeDatabase()
    result = run_grounded_query(db, query, provider=FakeProvider([action(sql=sql)]))
    assert result["status"] == "completed"
    assert ("execute_sql", sql) in db.calls
    assert "\x1b" not in str(result["trace"])
    assert any(event.get("sql_sha256") for event in result["trace"] if event["kind"] == "candidate")


def test_small_turn_budget_reserves_repairs_instead_of_exploration(query):
    db = FakeDatabase()
    provider = FakeProvider([action("sample_values", table="items", column="amount", limit=2)])
    result = run_grounded_query(
        db, query, provider=provider, budget=Budget(max_turns=3, max_repairs=2)
    )
    assert result["status"] == "failed"
    assert result["metrics"]["max_exploration"] == 0
    assert not any(call[0] == "sample_values" for call in db.calls)


def test_bad_provider_error_is_sanitized(query):
    provider = FakeProvider([RuntimeError("sk-secret /Users/private/model")])
    result = run_grounded_query(FakeDatabase(), query, provider=provider)
    assert "sk-secret" not in json.dumps(result)
    assert result["metrics"]["usage_unavailable_calls"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"outputs": []},
        {"tables": [" "]},
        {"grain": " "},
        {"numeric_rules": [123]},
        {"null_handling": "x" * 601},
    ],
)
def test_plan_fields_are_bounded_and_typed(changes):
    with pytest.raises(ValidationError):
        SQLPlan.model_validate(plan(**changes))


def test_real_sqlite_offline_plan_validation_and_execution(tmp_path, query):
    from dcma.nlq.database import SQLiteDatabase

    path = tmp_path / "unit-fixture.sqlite"
    with sqlite3.connect(path) as con:
        con.executescript("CREATE TABLE items(amount INTEGER); INSERT INTO items VALUES(1),(2);")
    before = path.read_bytes()
    result = run_grounded_query(SQLiteDatabase(path), query, provider=FakeProvider([action()]))
    assert result["status"] == "completed"
    assert result["execution"]["rows"] == [[3]]
    assert path.read_bytes() == before


def test_real_sqlite_syntax_failure_can_be_repaired(tmp_path, query):
    from dcma.nlq.database import SQLiteDatabase

    path = tmp_path / "unit-fixture.sqlite"
    with sqlite3.connect(path) as con:
        con.executescript("CREATE TABLE items(amount INTEGER); INSERT INTO items VALUES(1),(2);")
    provider = FakeProvider([action(sql="SELECT SUM( FROM items"), action()])
    result = run_grounded_query(SQLiteDatabase(path), query, provider=provider)
    assert result["status"] == "completed"
    assert result["metrics"]["repairs"] == 1


@pytest.fixture
def rag_transport(monkeypatch):
    """Fake metadata retrieval/embedding protocols, never fabricated benchmark labels."""
    from dcma.nlq import embeddings
    from dcma.nlq.grounding import compact_schema
    from dcma.nlq.retrieval import prompt_context

    instances = []
    embedding = {"provider": None}

    class Retriever:
        def __init__(self, schemas, *, database_id, embedding_provider=None):
            self.schemas = schemas
            self.database_id = database_id
            self.embedding_provider = embedding_provider
            self.calls = []
            self.packets = []
            instances.append(self)

        def retrieve(self, query, *, top_k=4, max_context_bytes=24000, timeout_seconds=None):
            self.calls.append((query, top_k, max_context_bytes))
            if self.embedding_provider:
                self.embedding_provider.embed([query], timeout_seconds=timeout_seconds)
            selected = "groups" if query == "group metadata" else "items"
            packet = {
                "schemas": [compact_schema(self.schemas[selected])],
                "tables": [selected],
                "inventory": list(self.schemas),
                "hits": [{"id": "schema:" + selected, "table": selected, "score": 1, "rank": 1}],
                "citations": [
                    {
                        "id": "schema:" + selected,
                        "table": selected,
                        "text": "UNIQUE_DUPLICATED_CITATION_EXCERPT",
                    }
                ],
                "metadata": {
                    "database_id": self.database_id,
                    "method": "unit-test-protocol",
                    "corpus_sha256": ("b" if query == "changed corpus" else "a") * 64,
                },
                "truncated": False,
                "dropped_tables": [],
                "coverage": {"returned_tables": 1, "total_tables": len(self.schemas)},
            }
            self.packets.append(copy.deepcopy(packet))
            return packet

    module = ModuleType("dcma.nlq.retrieval")
    module.SchemaRetriever = Retriever
    module.prompt_context = prompt_context
    monkeypatch.setitem(sys.modules, "dcma.nlq.retrieval", module)
    monkeypatch.setattr(
        embeddings, "create_embedding_provider", lambda options: embedding["provider"]
    )
    return instances, embedding


class RagDatabase(FakeDatabase):
    def describe_table(self, table, *, timeout_seconds=None):
        schema = super().describe_table(table, timeout_seconds=timeout_seconds)
        if table == "groups":
            schema["columns"][0]["name"] = "never_initially_visible_column"
        return schema


def test_rag_initial_context_is_identical_for_strategies_and_omits_unretrieved_columns(
    query, rag_transport
):
    providers = [FakeProvider([action()]), FakeProvider([action()])]
    for strategy, provider in zip(("single_pass", "agent"), providers, strict=True):
        result = run_rag_query(RagDatabase(), query, strategy, provider)
        assert result["status"] == "completed"
        assert result["metrics"]["workflow"] == "rag"
        assert result["metrics"]["retrieval"]["corpus_sha256"] == "a" * 64
        assert result["metrics"]["retrieval"]["initial"]["citation_ids"] == ["schema:items"]
        assert result["metrics"]["embedding_input_tokens"] == 0
        payload = str(provider.messages[0])
        assert "never_initially_visible_column" not in payload
        assert "groups" in payload  # Inventory is complete, columns are not.
        assert "complete registered schema" not in provider.messages[0][0]["content"]
        assert "only a retrieved subset" in provider.messages[0][0]["content"].lower()
    assert providers[0].messages[0][:3] == providers[1].messages[0][:3]


def test_rag_schema_reveal_returns_real_cached_schema_not_a_false_already_visible_hint(
    query, rag_transport
):
    provider = FakeProvider([action("describe_table", table="groups"), action()])
    database = RagDatabase()
    result = run_rag_query(database, query, provider=provider)
    assert result["status"] == "completed"
    assert result["metrics"]["retrieval"]["schema_reveals"] == 1
    assert "never_initially_visible_column" not in str(provider.messages[0])
    assert "never_initially_visible_column" in str(provider.messages[1])
    assert sum(call == ("describe_table", "groups") for call in database.calls) == 1


def test_rag_adaptive_retrieval_is_bounded_cached_and_audited(query, rag_transport):
    instances, _ = rag_transport
    probe = action("retrieve_context", value="group metadata", limit=2)
    provider = FakeProvider([probe, probe, action()])
    result = run_rag_query(RagDatabase(), query, provider=provider)
    assert result["status"] == "completed"
    assert len(instances[0].calls) == 2  # Initial retrieval plus one distinct adaptive query.
    assert result["metrics"]["retrieval"]["adaptive_calls"] == 1
    assert result["metrics"]["tool_cache_hits"] == 1
    assert result["metrics"]["exploration_attempts"] == 2
    assert "schema:groups" in str(provider.messages[1])


def test_rag_projects_initial_and_adaptive_feedback_without_losing_schema_facts(
    query, rag_transport
):
    instances, _ = rag_transport
    provider = FakeProvider([action("retrieve_context", value="group metadata", limit=2), action()])
    result = run_rag_query(RagDatabase(), query, provider=provider)
    assert result["status"] == "completed"
    feedback = [
        json.loads(message["content"])["untrusted_result"]
        for message in provider.messages[-1]
        if message["role"] == "user"
        and json.loads(message["content"]).get("tool")
        in {"retrieved_schema_context", "retrieve_context"}
    ]
    assert len(feedback) == 2
    for context, packet in zip(feedback, instances[0].packets, strict=True):
        assert context["schemas"] == packet["schemas"]
        assert context["inventory"] == packet["inventory"]
        assert context["truncated"] == packet["truncated"]
        assert context["dropped_tables"] == packet["dropped_tables"]
        assert "hits" not in context
        assert "UNIQUE_DUPLICATED_CITATION_EXCERPT" not in json.dumps(context)
        assert "score" not in json.dumps(context) and "rank" not in json.dumps(context)
    metrics = result["metrics"]["retrieval"]
    encoded = lambda value: len(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    )
    assert metrics["context_bytes_total"] == sum(encoded(context) for context in feedback)
    assert metrics["raw_packet_bytes_total"] == sum(
        encoded(packet) for packet in instances[0].packets
    )
    assert metrics["context_bytes_total"] < metrics["raw_packet_bytes_total"]
    assert metrics["initial"]["hits"][0]["rank"] == 1
    assert metrics["initial"]["coverage"] == instances[0].packets[0]["coverage"]


def test_single_pass_rag_does_not_allow_adaptive_calls(query, rag_transport):
    instances, _ = rag_transport
    provider = FakeProvider([action("retrieve_context", value="group metadata", limit=2)])
    result = run_rag_query(RagDatabase(), query, "single_pass", provider)
    assert result["status"] == "failed"
    assert len(instances[0].calls) == 1


def test_grounded_workflow_does_not_gain_a_retrieval_tool_by_accident(query):
    provider = FakeProvider([action("retrieve_context", value="metadata", limit=2), action()])
    result = run_grounded_query(FakeDatabase(), query, provider=provider)
    assert result["status"] == "completed"
    assert result["metrics"]["repairs"] == 1
    assert "retrieval" not in result["metrics"]


class FakeEmbedding:
    def __init__(self, *, unknown=False, tokens=25):
        self.input_tokens = self.requests = self.usage_unavailable_calls = 0
        self.unknown = unknown
        self.tokens = tokens
        self.metadata = {
            "provider": "unit-test-embedding",
            "model": "fixture-embedding",
            "model_digest": "c" * 64,
        }

    def embed(self, texts, timeout_seconds=None):
        self.requests += 1
        self.input_tokens += self.tokens
        if self.unknown:
            self.usage_unavailable_calls += 1
            raise ValueError("Malformed embedding response with unmetered usage")
        return [[1.0, 0.0] for _ in texts]


def test_rag_embedding_usage_is_separate_and_generation_input_unchanged(query, rag_transport):
    _, embedding = rag_transport
    embedding["provider"] = FakeEmbedding()
    provider = FakeProvider([action()])
    result = run_rag_query(
        RagDatabase(),
        query,
        provider=provider,
        retrieval_options={"backend": "hybrid", "embedding_model": "fixture-embedding"},
    )
    assert result["status"] == "completed"
    assert result["metrics"]["input_tokens"] == 40
    assert result["metrics"]["embedding_input_tokens"] == 25
    assert result["metrics"]["embedding_calls"] == 1
    assert result["metrics"]["retrieval"]["embedding_metadata"]["model_digest"] == "c" * 64


def test_rag_reserves_prompt_and_final_output_before_each_embedding_pass(query, rag_transport):
    _, embedding = rag_transport

    class BudgetedEmbedding(FakeEmbedding):
        def __init__(self):
            super().__init__()
            self.reservations = []

        def set_token_budget(self, remaining_tokens):
            self.reservations.append((self.requests, remaining_tokens))

        def embed(self, texts, timeout_seconds=None):
            assert self.reservations[-1][0] == self.requests
            return super().embed(texts, timeout_seconds=timeout_seconds)

    engine = embedding["provider"] = BudgetedEmbedding()
    provider = FakeProvider([action("retrieve_context", value="group metadata", limit=2), action()])
    result = run_rag_query(
        RagDatabase(),
        query,
        provider=provider,
        retrieval_options={"backend": "hybrid", "embedding_model": "fixture-embedding"},
    )
    assert result["status"] == "completed"
    assert len(engine.reservations) == 2
    assert 0 < engine.reservations[1][1] < engine.reservations[0][1] < 60000 - 2400


def test_rag_embedding_usage_unknown_stops_before_any_text_generation(query, rag_transport):
    _, embedding = rag_transport
    embedding["provider"] = FakeEmbedding(unknown=True)
    provider = FakeProvider([action()])
    result = run_rag_query(
        RagDatabase(),
        query,
        provider=provider,
        retrieval_options={"backend": "hybrid", "embedding_model": "fixture-embedding"},
    )
    assert result["status"] == "failed"
    assert result["error"] == "EMBEDDING_USAGE_UNAVAILABLE"
    assert provider.messages == []
    assert result["metrics"]["embedding_usage_unavailable_calls"] == 1


def test_rag_embeddings_count_against_total_token_budget(query, rag_transport):
    _, embedding = rag_transport
    embedding["provider"] = FakeEmbedding(tokens=60000)
    provider = FakeProvider([action()])
    result = run_rag_query(
        RagDatabase(),
        query,
        provider=provider,
        retrieval_options={"backend": "hybrid", "embedding_model": "fixture-embedding"},
    )
    assert result["status"] == "failed"
    assert "token budget exceeded" in result["error"]
    assert provider.messages == []


def test_rag_embedding_reused_provider_reports_only_this_run(query, rag_transport):
    _, embedding = rag_transport
    embedding["provider"] = FakeEmbedding()
    options = {"backend": "hybrid", "embedding_model": "fixture-embedding"}
    first = run_rag_query(
        RagDatabase(), query, provider=FakeProvider([action()]), retrieval_options=options
    )
    second = run_rag_query(
        RagDatabase(), query, provider=FakeProvider([action()]), retrieval_options=options
    )
    assert (
        first["metrics"]["embedding_input_tokens"]
        == second["metrics"]["embedding_input_tokens"]
        == 25
    )
    assert second["metrics"]["embedding_calls"] == 1


def test_rag_corpus_drift_fails_closed_without_a_repair_generation(query, rag_transport):
    provider = FakeProvider([action("retrieve_context", value="changed corpus", limit=2), action()])
    result = run_rag_query(RagDatabase(), query, provider=provider)
    assert result["status"] == "failed"
    assert result["error"] == "RETRIEVAL_INTEGRITY"
    assert len(provider.messages) == 1


@pytest.mark.parametrize(
    "options",
    [
        {"top_k": True},
        {"top_k": 11},
        {"max_context_bytes": 4095},
        {"backend": "unknown"},
        {"embedding_model": "not-for-bm25"},
        {"unknown": "field"},
    ],
)
def test_invalid_rag_options_fail_before_database_or_model_calls(query, options):
    database = RagDatabase()
    provider = FakeProvider([action()])
    with pytest.raises((TypeError, ValueError)):
        run_rag_query(database, query, provider=provider, retrieval_options=options)
    assert not database.calls and not provider.messages


def test_real_bm25_retrieval_uses_runtime_schema_without_an_embedding_factory(query, monkeypatch):
    from dcma.nlq import embeddings

    def forbidden_factory(options):
        raise AssertionError("BM25 must not construct or contact any embedding provider")

    monkeypatch.setattr(embeddings, "create_embedding_provider", forbidden_factory)
    provider = FakeProvider([action()])
    result = run_rag_query(FakeDatabase(), query, "single_pass", provider)
    assert result["status"] == "completed"
    initial = result["metrics"]["retrieval"]["initial"]
    assert "items" in initial["tables"]
    assert initial["citation_ids"]
    assert initial["metadata"]["method"] == "bm25"
    assert result["metrics"]["embedding_calls"] == 0
    context = json.loads(provider.messages[0][2]["content"])["untrusted_result"]
    assert set(context["inventory"]) == {"items", "groups"}
    assert len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode()) <= 24000


def test_real_bm25_empty_match_can_recover_by_revealing_a_registered_table():
    query = QueryRequest(database_id="unit-fixture", question="zzzxxyyqq?")
    provider = FakeProvider([action("describe_table", table="items"), action()])
    result = run_rag_query(FakeDatabase(), query, provider=provider)
    assert result["status"] == "completed"
    assert result["metrics"]["retrieval"]["initial"]["tables"] == []
    assert result["metrics"]["retrieval"]["schema_reveals"] == 1
    assert "CREATE TABLE" not in str(provider.messages[0])
    assert "CREATE TABLE" in str(provider.messages[1])
