from __future__ import annotations

import copy
import json
from hashlib import sha256

import pytest

from dcma.agent import Budget, BudgetExceeded, Decision, DraftFinding, run_agent
from dcma.contracts import ChangeRequest
from dcma.investigation import Investigation
from dcma.policy import compatibility_policy
from dcma.workspace import Project, Workspace


class ScriptedProvider:
    input_tokens = 0
    output_tokens = 0

    def __init__(self, decisions):
        self.decisions = iter(decisions)
        self.messages = []

    def decide(self, messages):
        self.messages = copy.deepcopy(messages)
        self.input_tokens += 100
        self.output_tokens += 50
        return next(self.decisions)


@pytest.fixture
def investigation():
    return Investigation(
        Workspace(Project.benchmark("mrr001")),
        ChangeRequest(
            request_id="agent-test",
            project_id="mrr001",
            table="subscription_periods",
            column="customer_id",
            kind="rename",
            new_name="new_customer_id",
        ),
    )


def finish(investigation):
    baseline = investigation.baseline()
    return Decision(
        action="finish",
        model_name=None,
        findings=[
            DraftFinding(
                model=f.model,
                classification=f.classification,
                reason=f.reason,
                evidence_ids=[f"{f.model}:L{f.evidence[0].start_line}"],
            )
            for f in baseline.findings
        ],
        conclusion="Evidence-backed assessment from scripted provider, not a live LLM.",
    )


def test_workflow_collects_and_validates_evidence(investigation):
    provider = ScriptedProvider([finish(investigation)])
    result = run_agent(investigation, "workflow", provider)
    assert result["metrics"]["tool_calls"] == 9
    assert result["metrics"]["input_tokens"] == 100
    assert result["metrics"]["cost_usd"] is None
    assert result["trace"][-1]["kind"] == "completed"
    assert not any("expected_observations" in m["content"] for m in provider.messages)


@pytest.mark.parametrize("allow_widening", [True, False])
@pytest.mark.parametrize("strategy", ["rules", "react", "workflow"])
def test_all_agent_strategies_export_the_captured_policy(investigation, strategy, allow_widening):
    project = investigation.workspace.project
    project.allow_lossless_integer_widening = allow_widening
    investigation = Investigation(Workspace(project), investigation.request)
    decisions = []
    if strategy == "react":
        decisions.extend(
            Decision(action=action, model_name=model, findings=None, conclusion=None)
            for action, model in [("inspect_schema", None), ("lineage", None)]
            + [
                (action, model)
                for model in investigation.workspace.models
                for action in ("read_model", "trace_column")
            ]
        )
    if strategy != "rules":
        decisions.append(finish(investigation))
    result = run_agent(
        investigation,
        strategy,
        ScriptedProvider(decisions) if strategy != "rules" else None,
        Budget(max_turns=12),
    )
    assert result["compatibility_policy"] == compatibility_policy(project)
    assert result["compatibility_policy"]["allow_lossless_integer_widening"] is allow_widening


def test_policy_fingerprint_is_stable_complete_and_changes_with_settings():
    project = Project.benchmark("mrr001")
    enabled = compatibility_policy(project)
    assert enabled == compatibility_policy(Project.benchmark("tpch001"))
    definition = {key: value for key, value in enabled.items() if key != "fingerprint_sha256"}
    encoded = json.dumps(
        definition, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    assert enabled["fingerprint_sha256"] == sha256(encoded).hexdigest()
    project.allow_lossless_integer_widening = False
    disabled = compatibility_policy(project)
    assert disabled["fingerprint_sha256"] != enabled["fingerprint_sha256"]
    assert disabled["name"] == "strict_output_contract"
    assert disabled["scope"] == enabled["scope"]
    assert str(project.root) not in json.dumps(enabled)


def test_finish_without_required_tools_fails(investigation):
    provider = ScriptedProvider([finish(investigation), finish(investigation)])
    with pytest.raises(ValueError, match="bounded repair"):
        run_agent(investigation, "react", provider)


def test_adaptive_loop_uses_same_tools(investigation):
    decisions = [
        Decision(action=action, model_name=model, findings=None, conclusion=None)
        for action, model in [("inspect_schema", None), ("lineage", None)]
        + [
            (action, model)
            for model in investigation.workspace.models
            for action in ("read_model", "trace_column")
        ]
    ]
    decisions.append(finish(investigation))
    result = run_agent(investigation, "react", ScriptedProvider(decisions), Budget(max_turns=12))
    assert result["metrics"]["turns"] == 9
    assert result["metrics"]["tool_calls"] == 8


def test_fabricated_citation_gets_one_repair(investigation):
    bad = finish(investigation)
    bad.findings[0].evidence_ids = ["made_up_model:L999"]
    result = run_agent(investigation, "workflow", ScriptedProvider([bad, finish(investigation)]))
    assert result["metrics"]["repairs"] == 1
    assert not result["metrics"]["first_attempt_valid"]


@pytest.mark.parametrize(
    "budget",
    [
        Budget(max_tool_calls=1),
        Budget(max_tokens=1),
        Budget(max_context_chars=1),
    ],
)
def test_budgets_stop_execution(investigation, budget):
    with pytest.raises(BudgetExceeded):
        run_agent(investigation, "workflow", ScriptedProvider([finish(investigation)]), budget)


def test_model_cannot_change_request_or_fingerprints(investigation):
    report = investigation.baseline()
    report.manifest_sha256 = "a" * 64
    with pytest.raises(ValueError, match="fingerprints"):
        investigation.validate_assessment(report)


def test_model_cannot_downgrade_a_confirmed_mechanical_failure(investigation):
    bad = finish(investigation)
    bad.findings[0].classification = "compatible"
    provider = ScriptedProvider([bad, finish(investigation)])
    result = run_agent(investigation, "workflow", provider)
    assert result["metrics"]["repairs"] == 1
    assert result["assessment"]["findings"][0]["classification"] == "confirmed_breaking"


def test_live_provider_requires_explicit_model(monkeypatch):
    from dcma.agent import OpenAIProvider

    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    with pytest.raises(ValueError, match="OPENAI_MODEL"):
        OpenAIProvider()


@pytest.mark.parametrize(
    "changes",
    [
        {"max_turns": 0},
        {"max_turns": True},
        {"max_tool_calls": -1},
        {"max_tokens": 1.5},
        {"max_context_chars": False},
        {"max_repairs": -1},
        {"max_repairs": 11},
        {"max_output_tokens": 0},
        {"max_seconds": 0},
        {"max_seconds": float("nan")},
        {"max_request_seconds": float("inf")},
        {"max_request_seconds": True},
    ],
)
def test_invalid_budgets_rejected_before_work(changes):
    with pytest.raises(ValueError):
        Budget(**changes)


def test_event_listener_cannot_mutate_or_abort_agent(investigation):
    callbacks = []

    def observer(event):
        callbacks.append(event)
        event["kind"] = "tampered"
        raise RuntimeError("Observer unavailable")

    result = run_agent(
        investigation, "workflow", ScriptedProvider([finish(investigation)]), on_event=observer
    )
    assert len(callbacks) == 1
    assert result["trace"][0]["kind"] == "started"
    assert result["trace"][1]["kind"] == "event_listener_failed"
    assert result["trace"][-1]["kind"] == "completed"
    assert result["review"]["migration_execution_authorized"] is False


def test_invalid_structured_response_gets_bounded_repair(investigation):
    class InvalidThenValid(ScriptedProvider):
        def decide(self, messages):
            self.input_tokens += 100
            self.output_tokens += 50
            result = next(self.decisions)
            if result is None:
                raise ValueError("Invalid model JSON must not be repeated")
            return result

    provider = InvalidThenValid([None, finish(investigation)])
    result = run_agent(investigation, "workflow", provider)
    assert result["metrics"]["repairs"] == 1
    assert result["metrics"]["input_tokens"] == 200
    assert result["metrics"]["output_tokens"] == 100
    assert "Invalid model JSON" not in str(result["trace"])


@pytest.mark.parametrize("earlier_deadline", [False, True])
def test_remaining_deadline_and_token_reservations_passed(investigation, earlier_deadline):
    import time

    if earlier_deadline:
        investigation.bind_deadline(time.monotonic() + 1)

    class BoundedProvider(ScriptedProvider):
        def estimate_input_tokens(self, messages):
            return 100

        def decide(self, messages, *, max_output_tokens, timeout_seconds):
            assert max_output_tokens == 400
            assert 0 < timeout_seconds <= 1
            return super().decide(messages)

    result = run_agent(
        investigation,
        "workflow",
        BoundedProvider([finish(investigation)]),
        Budget(max_tokens=500, max_seconds=180 if earlier_deadline else 1, max_request_seconds=90),
    )
    assert result["metrics"]["input_reservation"] == "provider_estimate"


def test_slow_token_estimation_cannot_start_a_request_after_deadline(monkeypatch, investigation):
    from types import SimpleNamespace

    from dcma import agent as migration_agent
    from dcma import deadlines

    clock = {"now": 0.0}
    fake_time = SimpleNamespace(monotonic=lambda: clock["now"])

    class SlowTokenizer(ScriptedProvider):
        def estimate_input_tokens(self, messages):
            clock["now"] = 2.0
            return 100

        def decide(self, messages, **kwargs):
            pytest.fail("No provider request may start after token estimation exhausts the budget")

    monkeypatch.setattr(migration_agent, "time", fake_time)
    monkeypatch.setattr(deadlines, "time", fake_time)
    with pytest.raises(BudgetExceeded, match="time budget"):
        run_agent(investigation, "workflow", SlowTokenizer([]), Budget(max_seconds=1))


@pytest.mark.parametrize("strategy", ["rules", "workflow"])
def test_slow_completion_observer_cannot_return_an_expired_assessment(
    monkeypatch, investigation, strategy
):
    from types import SimpleNamespace

    from dcma import agent as migration_agent
    from dcma import deadlines

    provider = ScriptedProvider([finish(investigation)]) if strategy == "workflow" else None
    clock = {"now": 0.0}
    fake_time = SimpleNamespace(monotonic=lambda: clock["now"])

    def listener(event):
        if event["kind"] == "completed":
            clock["now"] = 2.0

    monkeypatch.setattr(migration_agent, "time", fake_time)
    monkeypatch.setattr(deadlines, "time", fake_time)
    with pytest.raises(BudgetExceeded, match="time budget") as failure:
        run_agent(investigation, strategy, provider, Budget(max_seconds=1), listener)
    assert failure.value.metrics["seconds"] == 2.0


def test_failed_provider_preserves_usage_and_never_retries(investigation):
    from dcma.agent import ProviderError

    class FailedProvider(ScriptedProvider):
        model = "offline-model"
        usage_unavailable_calls = 0

        def decide(self, messages):
            self.input_tokens += 100
            self.output_tokens += 20
            self.usage_unavailable_calls += 1
            raise ProviderError("USAGE_UNAVAILABLE", "Usage is incomplete")

    provider = FailedProvider([])
    with pytest.raises(ProviderError) as failure:
        run_agent(investigation, "workflow", provider)
    assert failure.value.metrics["input_tokens"] == 100
    assert failure.value.metrics["output_tokens"] == 20
    assert failure.value.metrics["usage_complete"] is False
    assert failure.value.metrics["turns"] == 1
    assert failure.value.metrics["repairs"] == 0


def test_rules_does_not_create_or_call_provider(monkeypatch, investigation):
    monkeypatch.setattr("dcma.providers.create_provider", lambda: pytest.fail("Rules has no model"))
    result = run_agent(investigation)
    assert result["metrics"]["input_tokens"] == result["metrics"]["output_tokens"] == 0
    assert result["metrics"]["cost_usd"] == 0


def test_mutated_action_revalidated_before_dispatch(investigation):
    invalid = finish(investigation)
    invalid.action = "read_model"
    provider = ScriptedProvider([invalid, finish(investigation)])
    result = run_agent(investigation, "workflow", provider)
    assert result["metrics"]["repairs"] == 1


def test_native_local_workflow_uses_compact_inspected_evidence_offline(monkeypatch, investigation):
    from dcma import providers

    seen = []
    monkeypatch.setattr(
        providers,
        "ollama_model_metadata",
        lambda *a, **k: {
            "model": "qwen3:8b",
            "model_digest": "a" * 64,
            "num_ctx": 16384,
            "preflight_verified": True,
            "capabilities": ["completion"],
        },
    )

    def respond(host, endpoint, payload, timeout):
        seen.append(payload)
        return {
            "model": "qwen3:8b",
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 1000,
            "eval_count": 300,
            "message": {"role": "assistant", "content": finish(investigation).model_dump_json()},
        }

    monkeypatch.setattr(providers, "_request_json", respond)
    provider = providers.OllamaProvider()
    result = run_agent(investigation, "workflow", provider)
    assert len(seen) == 1 and len(seen[0]["messages"]) == 3
    assert result["metrics"]["tool_calls"] == 9
    assert result["metrics"]["evidence_mode"] == "retrieved"
    assert result["metrics"]["provider_metadata"]["preflight_verified"]
    assert "expected_observations" not in str(seen)
    assert provider.estimate_input_tokens(seen[0]["messages"]) + 2400 <= provider.num_ctx


@pytest.mark.parametrize("strategy", ["rules", "workflow"])
def test_final_validation_cannot_complete_after_deadline(monkeypatch, investigation, strategy):
    from dcma import agent as migration_agent

    clock = {"now": 0.0}
    validate = investigation.validate_assessment

    def late_validation(report):
        validate(report)
        clock["now"] = 2.0

    provider = ScriptedProvider([finish(investigation)]) if strategy == "workflow" else None
    monkeypatch.setattr(migration_agent.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(investigation, "validate_assessment", late_validation)
    with pytest.raises(BudgetExceeded, match="time budget") as failure:
        run_agent(investigation, strategy, provider, Budget(max_seconds=1))
    assert not any(event["kind"] == "completed" for event in failure.value.trace)
    assert failure.value.metrics["seconds"] == 2.0


class GroundedProvider:
    input_tokens = 0
    output_tokens = 0

    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.schemas = []
        self.messages = []

    def generate_json(self, messages, *, schema):
        self.messages = copy.deepcopy(messages)
        self.schemas.append(schema)
        self.input_tokens += 100
        self.output_tokens += 50
        return next(self.outputs)


def grounded_output(investigation):
    return {
        "findings": {
            f.model: {
                "reason": f"Model {f.model} explanation.",
                "evidence_ids": [f"{f.model}:L{f.evidence[0].start_line}"] * 2,
            }
            for f in investigation.baseline().findings
        },
        "conclusion": "Scripted grounded explanation, not a live LLM.",
    }


def test_grounded_constrains_scope_and_citations(investigation):
    provider = GroundedProvider([grounded_output(investigation)])
    result = run_agent(investigation, "grounded", provider)
    schema = provider.schemas[0]
    models = list(investigation.workspace.models)
    assert schema["properties"]["findings"]["required"] == models
    assert schema["properties"]["findings"]["additionalProperties"] is False
    allowed = schema["properties"]["findings"]["properties"][models[0]]["properties"][
        "evidence_ids"
    ]["items"]["enum"]
    assert allowed and all(ref.split(":L")[0] in models for ref in allowed)
    assert len(provider.messages) == 3
    assert "evidence_context" in provider.messages[-1]["content"]
    assert result["metrics"]["first_attempt_valid"] is True
    assert result["metrics"]["turns"] == 1
    mechanical = {f.model: f.classification for f in investigation.baseline().findings}
    for finding in result["assessment"]["findings"]:
        assert finding["classification"] == mechanical[finding["model"]]
        assert len(finding["evidence"]) == 1  # duplicate IDs are collapsed


def test_grounded_repairs_missing_model_once(investigation):
    bad = grounded_output(investigation)
    bad["findings"].pop(next(iter(bad["findings"])))
    provider = GroundedProvider([bad, grounded_output(investigation)])
    result = run_agent(investigation, "grounded", provider)
    assert result["metrics"]["repairs"] == 1
    assert result["metrics"]["first_attempt_valid"] is False
    assert any(e["kind"] == "validation_failed" for e in result["trace"])


def test_grounded_fails_closed_after_repair_budget(investigation):
    provider = GroundedProvider([{"findings": {}, "conclusion": "x"}] * 2)
    with pytest.raises(ValueError):
        run_agent(investigation, "grounded", provider)


def test_grounded_requires_constrained_provider(investigation):
    with pytest.raises(ValueError, match="constrained JSON"):
        run_agent(investigation, "grounded", ScriptedProvider([]))


def test_native_local_grounded_sends_case_schema_offline(monkeypatch, investigation):
    from dcma import providers

    seen = []
    monkeypatch.setattr(
        providers,
        "ollama_model_metadata",
        lambda *a, **k: {
            "model": "qwen3:8b",
            "model_digest": "a" * 64,
            "num_ctx": 32768,
            "preflight_verified": True,
            "capabilities": ["completion"],
        },
    )

    def respond(host, endpoint, payload, timeout):
        seen.append(payload)
        return {
            "model": "qwen3:8b",
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 1000,
            "eval_count": 300,
            "message": {"role": "assistant", "content": json.dumps(grounded_output(investigation))},
        }

    monkeypatch.setattr(providers, "_request_json", respond)
    provider = providers.OllamaProvider(num_ctx=32768)
    result = run_agent(investigation, "grounded", provider)
    assert len(seen) == 1
    assert seen[0]["format"]["properties"]["findings"]["required"] == list(
        investigation.workspace.models
    )
    assert result["metrics"]["evidence_mode"] == "retrieved"
    assert result["trace"][-1]["kind"] == "completed"
