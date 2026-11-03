"""Offline migration provider boundaries; these tests never call a model daemon."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from dcma import providers
from dcma.agent import Decision, OpenAIProvider, ProviderError


def metadata():
    return {
        "provider": "ollama",
        "model": "qwen3:8b",
        "model_digest": "a" * 64,
        "ollama_version": "test",
        "num_ctx": 16384,
        "capabilities": ["completion", "thinking"],
        "preflight_verified": True,
        "remote": False,
    }


def decision():
    return Decision(action="inspect_schema", model_name=None, findings=None, conclusion=None)


def response():
    return {
        "model": "qwen3:8b",
        "done": True,
        "done_reason": "stop",
        "message": {"role": "assistant", "content": decision().model_dump_json()},
        "prompt_eval_count": 100,
        "eval_count": 20,
    }


@pytest.fixture
def transport(monkeypatch):
    calls = []
    monkeypatch.setattr(providers, "ollama_model_metadata", lambda *a, **k: metadata())

    def chat(host, endpoint, payload, timeout):
        calls.append((host, endpoint, copy.deepcopy(payload), timeout))
        return response()

    monkeypatch.setattr(providers, "_request_json", chat)
    return calls


@pytest.fixture
def messages():
    return [{"role": "system", "content": "Assess only inspected migration evidence."}]


def test_default_constructor_is_offline_and_local(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.setattr(providers, "_request_json", lambda *a, **k: pytest.fail("Network call"))
    provider = providers.create_provider()
    assert provider.model == "qwen3:8b"
    assert provider.num_ctx == 16384
    assert not provider.metadata["preflight_verified"]
    assert provider.metadata["usage_complete"]


@pytest.mark.parametrize(
    "host",
    [
        "https://127.0.0.1:11434",
        "http://example.com",
        "http://10.0.0.1:11434",
        "http://user:password@127.0.0.1:11434",
        "http://127.0.0.1:11434/path",
        "http://127.0.0.1:11434?query=1",
        "http://localhost:0",
        " http://localhost:11434",
    ],
)
def test_remote_and_ambiguous_hosts_rejected(host):
    with pytest.raises(ValueError, match="loopback"):
        providers.OllamaProvider(host=host)


@pytest.mark.parametrize("model", ["", " ", "qwen3:cloud", "qwen3-cloud", "name\nother"])
def test_invalid_and_cloud_models_rejected(model):
    with pytest.raises(ValueError):
        providers.OllamaProvider(model)


def test_native_payload_uses_migration_schema_and_limits(transport, messages):
    provider = providers.OllamaProvider(host="http://localhost:11434")
    actual = provider.decide(messages, max_output_tokens=300, timeout_seconds=12)
    assert actual == decision()
    assert len(transport) == 1
    host, endpoint, payload, timeout = transport[0]
    assert host == "http://127.0.0.1:11434"
    assert endpoint == "/api/chat"
    assert payload["stream"] is False and payload["think"] is False
    assert payload["options"] == {
        "num_ctx": 16384,
        "num_predict": 300,
        "temperature": 0,
        "seed": 42,
    }
    assert payload["format"]["title"] == "MigrationDecision"
    assert 0 < timeout <= 12
    assert provider.input_tokens == 100 and provider.output_tokens == 20
    assert provider.metadata["model_digest"] == "a" * 64
    assert "host" not in provider.metadata


def test_schema_has_action_specific_argument_contracts():
    schema = providers.decision_schema()
    variants = {
        item["properties"]["action"]["const"]: item["properties"] for item in schema["anyOf"]
    }
    assert variants["read_model"]["model_name"]["type"] == "string"
    assert variants["inspect_schema"]["model_name"] == {"type": "null"}
    assert variants["finish"]["findings"]["minItems"] == 1
    assert variants["lineage"]["findings"] == {"type": "null"}


@pytest.mark.parametrize(
    "change,code",
    [
        ({"done": False}, "INCOMPLETE_RESPONSE"),
        ({"done_reason": "length"}, "INCOMPLETE_RESPONSE"),
        ({"model": "other:8b"}, "MODEL_MISMATCH"),
        ({"model": None}, "MODEL_MISMATCH"),
        ({"remote": True}, "MODEL_MISMATCH"),
        ({"prompt_eval_count": None}, "USAGE_UNAVAILABLE"),
        ({"eval_count": True}, "USAGE_UNAVAILABLE"),
        ({"eval_count": 301}, "ACCOUNTING_LIMIT"),
        ({"prompt_eval_count": 16384}, "ACCOUNTING_LIMIT"),
        ({"message": {"role": "user", "content": "x"}}, "INVALID_RESPONSE"),
        (
            {"message": {"role": "assistant", "content": "{}", "thinking": "unexpected"}},
            "THINKING_MISMATCH",
        ),
    ],
)
def test_untrusted_response_fails_closed_with_known_usage(
    monkeypatch, transport, messages, change, code
):
    raw = {**response(), **change}
    monkeypatch.setattr(providers, "_request_json", lambda *a: raw)
    provider = providers.OllamaProvider()
    with pytest.raises(ProviderError) as failure:
        provider.decide(messages, max_output_tokens=300, timeout_seconds=10)
    assert failure.value.code == code
    assert provider.input_tokens == (
        raw["prompt_eval_count"] if type(raw.get("prompt_eval_count")) is int else 0
    )
    assert provider.output_tokens == (
        raw["eval_count"] if type(raw.get("eval_count")) is int else 0
    )
    if code == "USAGE_UNAVAILABLE":
        assert provider.usage_unavailable_calls == 1
        with pytest.raises(ProviderError, match="cannot continue"):
            provider.decide(messages, max_output_tokens=300, timeout_seconds=10)


def test_transport_failure_is_not_retried_and_usage_unknown(monkeypatch, transport, messages):
    calls = []

    def fail(*args):
        calls.append(args)
        raise TimeoutError("PRIVATE connection failure")

    monkeypatch.setattr(providers, "_request_json", fail)
    provider = providers.OllamaProvider()
    with pytest.raises(ProviderError) as failure:
        provider.decide(messages, max_output_tokens=300, timeout_seconds=10)
    assert failure.value.code == "REQUEST_FAILED" and "PRIVATE" not in str(failure.value)
    assert len(calls) == 1 and provider.usage_unavailable_calls == 1
    assert not provider.metadata["usage_complete"]


def test_identity_rechecked_before_each_content_request(monkeypatch, transport, messages):
    identities = iter([metadata(), {**metadata(), "model_digest": "b" * 64}])
    monkeypatch.setattr(providers, "ollama_model_metadata", lambda *a, **k: next(identities))
    provider = providers.OllamaProvider()
    provider.decide(messages, max_output_tokens=300, timeout_seconds=10)
    with pytest.raises(ProviderError) as failure:
        provider.decide(messages, max_output_tokens=300, timeout_seconds=10)
    assert failure.value.code == "MODEL_MISMATCH"
    assert len(transport) == 1


def test_invalid_decision_is_repairable_but_usage_retained(monkeypatch, transport, messages):
    monkeypatch.setattr(
        providers,
        "_request_json",
        lambda *a: {
            **response(),
            "message": {"role": "assistant", "content": '{"action":"finish"}'},
        },
    )
    provider = providers.OllamaProvider()
    with pytest.raises(ValueError, match="valid migration decision"):
        provider.decide(messages, max_output_tokens=300, timeout_seconds=10)
    assert provider.input_tokens == 100 and provider.output_tokens == 20
    assert provider.usage_unavailable_calls == 0


def test_context_bound_fails_before_any_request(monkeypatch, messages):
    monkeypatch.setattr(
        providers, "ollama_model_metadata", lambda *a, **k: pytest.fail("Preflight")
    )
    with pytest.raises(ProviderError) as failure:
        providers.OllamaProvider(num_ctx=100).decide(
            messages, max_output_tokens=50, timeout_seconds=10
        )
    assert failure.value.code == "CONTEXT_LIMIT"


def test_openai_failed_usage_is_accounted_without_hidden_retry():
    class Responses:
        def create(self, **kwargs):
            assert kwargs["max_output_tokens"] == 123
            return SimpleNamespace(
                usage=SimpleNamespace(input_tokens=100, output_tokens=12),
                status="incomplete",
                output_text="{}",
            )

    class Client:
        def with_options(self, **kwargs):
            assert kwargs == {"timeout": 4, "max_retries": 0}
            return SimpleNamespace(responses=Responses())

    provider = OpenAIProvider.__new__(OpenAIProvider)
    provider.client = Client()
    provider.model = "explicit-offline-model"
    provider.max_output_tokens = 1000
    provider.input_tokens = provider.output_tokens = provider.usage_unavailable_calls = 0
    with pytest.raises(ProviderError) as failure:
        provider.decide([], max_output_tokens=123, timeout_seconds=4)
    assert failure.value.code == "INCOMPLETE_RESPONSE"
    assert provider.input_tokens == 100 and provider.output_tokens == 12


def test_extra_fields_and_incoherent_actions_rejected():
    for change in [
        {"model_name": "model"},
        {"findings": []},
        {"conclusion": "extra"},
        {"sql": "DROP TABLE t"},
    ]:
        with pytest.raises(ValidationError):
            Decision.model_validate({**decision().model_dump(), **change})
