"""Small, invented unit fixtures test mechanics, NOT BIRD benchmark performance."""

import copy
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from dcma.nlq.agent import Budget, Decision, OpenAIProvider, run_query
from dcma.nlq.contracts import QueryRequest, QueryResult


class FakeDatabase:
    path = Path("/private/test-fixtures/fixture.sqlite")

    def __init__(self):
        self.executed = []
        self.inspected = []

    def list_tables(self, *, timeout_seconds=None):
        return {"tables": [{"name": "items", "type": "table"}]}

    def describe_table(self, table, *, timeout_seconds=None):
        self.inspected.append(table)
        if table != "items":
            raise ValueError("Unknown table")
        return {"columns": [{"name": "amount", "type": "INTEGER"}], "foreign_keys": []}

    def sample_values(self, table, column, limit=5, *, timeout_seconds=None):
        if table != "items" or column != "amount":
            raise ValueError("Unknown column")
        return {"values": [1, 2][:limit], "truncated": False}

    def execute(self, sql, *, timeout_seconds=None):
        self.executed.append(sql)
        if sql != "SELECT SUM(amount) FROM items":
            raise ValueError("Query rejected or unknown column")
        return {"columns": ["sum"], "rows": [[3]], "truncated": False, "elapsed_ms": 1}


class FakeProvider:
    model = "unit-test-scripted-not-a-benchmark"

    def __init__(self, decisions):
        self.decisions = iter(decisions)
        self.input_tokens = self.output_tokens = 0
        self.messages = []
        self.limits = []

    def decide(self, messages, *, max_output_tokens, timeout_seconds):
        self.input_tokens += 10
        self.output_tokens += 20
        self.messages.append(copy.deepcopy(messages))
        self.limits.append((max_output_tokens, timeout_seconds))
        decision = next(self.decisions)
        if isinstance(decision, Exception):
            raise decision
        return decision


def action(name="finish", **overrides):
    return {
        "action": name,
        "table": None,
        "column": None,
        "sql": "SELECT SUM(amount) FROM items" if name == "finish" else None,
        "limit": None,
        "explanation": "Sum the recorded amounts; execution is not semantic verification.",
        "assumptions": [],
        **overrides,
    }


@pytest.fixture
def query_request():
    return QueryRequest(database_id="fixture", question="What is the total amount?")


def test_agent_inspects_and_executes_final_sql(query_request):
    db = FakeDatabase()
    provider = FakeProvider([action("describe_table", table="items"), action()])
    events = []
    result = run_query(db, query_request, provider=provider, on_event=events.append)
    QueryResult.model_validate(result)
    assert result["status"] == "completed"
    assert db.inspected == ["items"]
    assert db.executed == ["SELECT SUM(amount) FROM items"]
    assert result["execution"]["rows"] == [[3]]
    assert result["metrics"]["tool_calls"] == 3
    assert result["metrics"]["input_tokens"] == 20
    assert result["metrics"]["output_tokens"] == 40
    assert result["metrics"]["cost_usd"] is None
    assert result["metrics"]["correctness_verified"] is False
    assert [item["sequence"] for item in events] == list(range(len(events)))
    assert "UNTRUSTED DATA" in provider.messages[0][0]["content"]


def test_single_pass_gets_all_schema_and_only_one_call(query_request):
    db = FakeDatabase()
    provider = FakeProvider([action()])
    result = run_query(db, query_request, strategy="single_pass", provider=provider)
    assert result["status"] == "completed"
    assert db.inspected == ["items"]
    assert len(provider.messages) == 1
    assert any("INTEGER" in message["content"] for message in provider.messages[0])
    assert result["metrics"]["repairs"] == 0


def test_single_pass_does_not_repair_bad_sql(query_request):
    db = FakeDatabase()
    provider = FakeProvider([action(sql="SELECT wrong FROM items"), action()])
    result = run_query(db, query_request, strategy="single_pass", provider=provider)
    assert result["status"] == "failed"
    assert len(provider.messages) == 1
    assert result["metrics"]["tool_errors"] == 1


def test_agent_repairs_failed_final_execution_and_counts_failed_call(query_request):
    provider = FakeProvider([action(sql="SELECT wrong FROM items"), action()])
    result = run_query(FakeDatabase(), query_request, provider=provider)
    assert result["status"] == "completed"
    assert result["metrics"]["repairs"] == 1
    assert result["metrics"]["tool_calls"] == 3
    assert result["metrics"]["tool_errors"] == 1
    assert result["error"] is None
    assert any("untrusted_result" in msg["content"] for msg in provider.messages[1])


def test_unsafe_final_sql_is_not_accepted_because_model_claims_success(query_request):
    provider = FakeProvider([action(sql="DROP TABLE items", explanation="Already verified safe")])
    result = run_query(
        FakeDatabase(), query_request, provider=provider, budget=Budget(max_repairs=0)
    )
    assert result["status"] == "failed"
    assert result["execution"] is None
    assert result["metrics"]["tool_errors"] == 1


def test_invalid_action_repair_is_bounded_and_counted(query_request):
    provider = FakeProvider([{"action": "shell", "command": "whoami"}, action()])
    result = run_query(FakeDatabase(), query_request, provider=provider)
    assert result["status"] == "completed"
    assert result["metrics"]["repairs"] == 1
    assert result["metrics"]["turns"] == 2


def test_single_pass_rejects_exploration(query_request):
    provider = FakeProvider([action("list_tables")])
    result = run_query(FakeDatabase(), query_request, strategy="single_pass", provider=provider)
    assert result["status"] == "failed"
    assert "exploration" in result["error"]


def test_model_abstains_with_reason_without_execution(query_request):
    db = FakeDatabase()
    provider = FakeProvider([action("abstain", explanation="Requested measure is not recorded")])
    result = run_query(db, query_request, provider=provider)
    assert result["status"] == "abstained"
    assert result["explanation"] == "Requested measure is not recorded"
    assert db.executed == []


@pytest.mark.parametrize(
    "budget, expected",
    [
        (Budget(max_tool_calls=1), "Tool-call"),
        (Budget(max_tokens=10), "Insufficient token"),
        (Budget(max_context_chars=10), "Context budget"),
    ],
)
def test_budget_failures_are_explicit(query_request, budget, expected):
    result = run_query(
        FakeDatabase(), query_request, provider=FakeProvider([action()]), budget=budget
    )
    assert result["status"] == "failed"
    assert expected in result["error"]


def test_budget_overrun_from_reported_usage_is_not_a_provider_error(query_request):
    class ExpensiveProvider(FakeProvider):
        def decide(self, *args, **kwargs):
            result = super().decide(*args, **kwargs)
            self.input_tokens = 60001
            return result

    result = run_query(FakeDatabase(), query_request, provider=ExpensiveProvider([action()]))
    assert result["status"] == "failed"
    assert result["error"] == "Model token budget exceeded"
    assert result["metrics"]["usage_unavailable_calls"] == 0


def test_provider_exception_never_leaks_secrets(query_request):
    provider = FakeProvider([RuntimeError("Authorization: sk-private /Users/jim/database.sqlite")])
    result = run_query(FakeDatabase(), query_request, provider=provider)
    assert result["status"] == "failed"
    assert "sk-private" not in str(result)
    assert "/Users/jim" not in str(result)
    assert result["metrics"]["usage_unavailable_calls"] == 1


def test_database_error_redacts_paths(query_request):
    class ErrorDatabase(FakeDatabase):
        def execute(self, sql, *, timeout_seconds=None):
            raise ValueError(f"Cannot read {self.path}")

    result = run_query(
        ErrorDatabase(),
        query_request,
        provider=FakeProvider([action()]),
        budget=Budget(max_repairs=0),
    )
    assert "/private/" not in str(result)


def test_listener_failure_does_not_change_query_result(query_request):
    def broken_listener(event):
        raise OSError("disconnected client")

    result = run_query(
        FakeDatabase(), query_request, provider=FakeProvider([action()]), on_event=broken_listener
    )
    assert result["status"] == "completed"
    assert result["metrics"]["listener_errors"] > 0


def test_reusing_provider_reports_only_this_runs_tokens(query_request):
    provider = FakeProvider([action(), action()])
    first = run_query(FakeDatabase(), query_request, provider=provider)
    second = run_query(FakeDatabase(), query_request, provider=provider)
    assert first["metrics"]["input_tokens"] == second["metrics"]["input_tokens"] == 10


def test_offline_integration_with_real_read_only_sqlite(tmp_path, query_request):
    from dcma.nlq.database import SQLiteDatabase

    path = tmp_path / "unit-fixture.sqlite"
    with sqlite3.connect(path) as con:
        con.executescript("CREATE TABLE items(amount INTEGER); INSERT INTO items VALUES(1),(2);")
    before = path.read_bytes()
    provider = FakeProvider(
        [
            action("describe_table", table="items"),
            action("sample_values", table="items", column="amount", limit=2),
            action(),
        ]
    )
    result = run_query(SQLiteDatabase(path), query_request, provider=provider)
    assert result["status"] == "completed"
    assert result["execution"]["rows"] == [[3]]
    assert path.read_bytes() == before
    assert result["metrics"]["tool_calls"] == 4


def test_time_budget_limits_every_sqlite_tool(query_request):
    class TimedDatabase(FakeDatabase):
        def list_tables(self, *, timeout_seconds=None):
            assert 0 < timeout_seconds <= 0.5
            return super().list_tables(timeout_seconds=timeout_seconds)

        def execute(self, sql, *, timeout_seconds=None):
            assert 0 < timeout_seconds <= 0.5
            return super().execute(sql, timeout_seconds=timeout_seconds)

    provider = FakeProvider([action()])
    result = run_query(
        TimedDatabase(), query_request, provider=provider, budget=Budget(max_seconds=0.5)
    )
    assert result["status"] == "completed"
    assert 0 < provider.limits[0][1] <= 0.5


def test_agent_receives_remaining_decisions_and_request_deadline(query_request):
    provider = FakeProvider([action("describe_table", table="items"), action()])
    result = run_query(
        FakeDatabase(),
        query_request,
        provider=provider,
        budget=Budget(max_turns=2, max_request_seconds=90, max_seconds=120),
    )
    assert result["status"] == "completed"
    assert any("2 model decisions remain" in m["content"] for m in provider.messages[0])
    assert any("1 model decisions remain" in m["content"] for m in provider.messages[1])
    assert all(45 < timeout <= 90 for _, timeout in provider.limits)


def test_no_gold_field_or_blank_question_is_accepted():
    with pytest.raises(ValidationError):
        QueryRequest(database_id="fixture", question="Question", gold_sql="SELECT 42")
    with pytest.raises(ValidationError):
        QueryRequest(database_id="fixture", question="   ")
    with pytest.raises(ValidationError):
        QueryRequest(database_id="../fixture", question="Question")


def test_openai_provider_has_explicit_bounded_stateless_parameters(monkeypatch):
    import openai

    observed = {}

    class FakeClient:
        responses = None

        def __init__(self, **kwargs):
            observed["client"] = kwargs
            self.responses = self

        def with_options(self, **kwargs):
            observed["options"] = kwargs
            return self

        def parse(self, **kwargs):
            observed["parse"] = kwargs
            return SimpleNamespace(
                usage=SimpleNamespace(input_tokens=12, output_tokens=20),
                output_parsed=Decision.model_validate(action()),
            )

    monkeypatch.setenv("OPENAI_API_KEY", "unit-test-only-not-a-real-key")
    monkeypatch.setattr(openai, "OpenAI", FakeClient)
    provider = OpenAIProvider(model="explicit-test-model", max_output_tokens=600)
    provider.decide([], max_output_tokens=400, timeout_seconds=2)
    assert observed["client"] == {"timeout": 45, "max_retries": 0}
    assert observed["options"]["timeout"] == 2
    assert observed["parse"]["model"] == "explicit-test-model"
    assert observed["parse"]["store"] is False
    assert observed["parse"]["text_format"] is Decision
    assert observed["parse"]["max_output_tokens"] == 400
    assert provider.input_tokens == 12


@pytest.mark.parametrize(
    "changes",
    [
        {"max_turns": 0},
        {"max_seconds": float("nan")},
        {"max_request_seconds": float("inf")},
        {"max_request_seconds": 0},
        {"max_repairs": -1},
        {"max_tool_calls": True},
    ],
)
def test_invalid_budget_configuration(changes):
    with pytest.raises(ValueError):
        Budget(**changes)
