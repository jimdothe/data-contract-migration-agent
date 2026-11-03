"""Fake-transport software tests; no model inference or generated benchmark labels."""

from __future__ import annotations

import math

import pytest

from dcma.nlq import embeddings
from dcma.nlq.embeddings import (
    EmbeddingError,
    OllamaEmbeddingProvider,
    create_embedding_provider,
    validate_retrieval_options,
)


@pytest.fixture
def transport(monkeypatch):
    calls = []

    def respond(host, endpoint, payload, timeout_seconds):
        calls.append((host, endpoint, payload, timeout_seconds))
        if endpoint == "/api/version":
            return {"version": "test-transport"}
        if endpoint == "/api/tags":
            return {"models": [{"name": "test-embed:latest", "digest": "a" * 64}]}
        if endpoint == "/api/show":
            return {"capabilities": ["embedding"]}
        assert endpoint == "/api/embed"
        return {
            "model": "test-embed",
            "embeddings": [[1.0, 0.25, -0.5] for _text in payload["input"]],
            "prompt_eval_count": 7,
        }

    monkeypatch.setattr(embeddings, "_request_json", respond)
    return calls, respond


def test_construction_and_lexical_factory_never_contact_a_model(monkeypatch):
    monkeypatch.setattr(
        embeddings, "_request_json", lambda *_a, **_kw: pytest.fail("No implicit model calls")
    )
    assert create_embedding_provider() is None
    assert create_embedding_provider({"backend": "bm25"}) is None
    provider = create_embedding_provider({"backend": "hybrid", "embedding_model": "test-embed"})
    assert provider.metadata["preflight_verified"] is False
    assert provider.requests == provider.input_tokens == 0


def test_local_attestation_batches_and_usage_without_credentials(transport, monkeypatch):
    calls, _respond = transport
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-used")
    provider = OllamaEmbeddingProvider("test-embed", host="http://localhost:11434")
    vectors = provider.embed(["Metadata fixture"] * 9)
    assert len(vectors) == 9
    assert provider.requests == 2 and provider.input_tokens == 14
    assert provider.usage_unavailable_calls == 0
    assert [item[1] for item in calls] == [
        "/api/version",
        "/api/tags",
        "/api/show",
        "/api/embed",
        "/api/embed",
    ]
    assert len(calls[-2][2]["input"]) == 8 and len(calls[-1][2]["input"]) == 1
    assert calls[-1][2]["truncate"] is False
    assert "must-not-be-used" not in str(calls)
    assert all(item[0] == "http://127.0.0.1:11434" for item in calls)
    assert provider.metadata["model_digest"] == "a" * 64
    assert provider.metadata["dimensions"] == 3
    assert "host" not in provider.metadata


@pytest.mark.parametrize(
    "options",
    [
        {"backend": "other"},
        {"backend": "hybrid"},
        {"embedding_model": "test-embed"},
        {"ollama_host": "http://localhost:11434"},
        {"top_k": True},
        {"top_k": 0},
        {"top_k": 11},
        {"max_context_bytes": 100},
        {"max_context_bytes": 60001},
        {"unexpected": True},
        {"backend": "hybrid", "embedding_model": "test:cloud"},
        {
            "backend": "hybrid",
            "embedding_model": "test-embed",
            "ollama_host": "https://example.com",
        },
    ],
)
def test_invalid_config_rejected_before_transport(monkeypatch, options):
    monkeypatch.setattr(embeddings, "_request_json", lambda *_a: pytest.fail("No transport"))
    with pytest.raises((ValueError, TypeError)):
        validate_retrieval_options(options)


@pytest.mark.parametrize("texts", [[], [""], ["   "], [True], ["x" * 8193], ["é" * 4097]])
def test_metadata_input_caps_before_transport(monkeypatch, texts):
    monkeypatch.setattr(embeddings, "_request_json", lambda *_a: pytest.fail("No transport"))
    with pytest.raises(ValueError):
        OllamaEmbeddingProvider("test-embed").embed(texts)


@pytest.mark.parametrize("timeout", [0, -1, True, math.nan, math.inf, "ten"])
def test_invalid_timeout_never_submits(timeout, transport):
    calls, _ = transport
    with pytest.raises(ValueError):
        OllamaEmbeddingProvider("test-embed").embed(["metadata"], timeout_seconds=timeout)
    assert calls == []


@pytest.mark.parametrize(
    "replacement",
    [
        {"models": []},
        {
            "models": [
                {"name": "test-embed", "digest": "a" * 64, "remote_host": "https://example.com"}
            ]
        },
        {"models": [{"name": "test-embed", "digest": "invalid"}]},
    ],
)
def test_unattested_or_remote_model_never_receives_metadata(transport, monkeypatch, replacement):
    calls, original = transport

    def fake(host, endpoint, payload, timeout):
        value = original(host, endpoint, payload, timeout)
        return replacement if endpoint == "/api/tags" else value

    monkeypatch.setattr(embeddings, "_request_json", fake)
    with pytest.raises(EmbeddingError):
        OllamaEmbeddingProvider("test-embed").embed(["metadata"])
    assert all(item[1] != "/api/embed" for item in calls)


@pytest.mark.parametrize(
    "change",
    [
        {"embeddings": []},
        {"embeddings": [[]]},
        {"embeddings": [[0, 0]]},
        {"embeddings": [[True, 1]]},
        {"embeddings": [[math.nan, 1]]},
        {"embeddings": [[math.inf, 1]]},
        {"embeddings": [[10**400, 1]]},
        {"embeddings": [[1] * 4097]},
        {"model": "different-embed"},
        {"prompt_eval_count": None},
        {"prompt_eval_count": True},
    ],
)
def test_malformed_response_is_not_retried_or_silently_accepted(transport, monkeypatch, change):
    calls, original = transport

    def fake(host, endpoint, payload, timeout):
        result = original(host, endpoint, payload, timeout)
        return {**result, **change} if endpoint == "/api/embed" else result

    monkeypatch.setattr(embeddings, "_request_json", fake)
    provider = OllamaEmbeddingProvider("test-embed")
    with pytest.raises(EmbeddingError):
        provider.embed(["metadata"])
    assert len([item for item in calls if item[1] == "/api/embed"]) == 1
    assert provider.requests == 1
    assert provider.usage_unavailable_calls == (1 if "prompt_eval_count" in change else 0)


def test_embedding_capability_is_required_before_submitting(transport, monkeypatch):
    calls, original = transport

    def fake(host, endpoint, payload, timeout):
        result = original(host, endpoint, payload, timeout)
        return {"capabilities": ["completion"]} if endpoint == "/api/show" else result

    monkeypatch.setattr(embeddings, "_request_json", fake)
    with pytest.raises(EmbeddingError, match="embedding capability"):
        OllamaEmbeddingProvider("test-embed").embed(["metadata"])
    assert all(item[1] != "/api/embed" for item in calls)


def test_embedding_budget_is_reserved_before_inference_and_can_be_reset(transport):
    calls, _ = transport
    provider = OllamaEmbeddingProvider("test-embed")
    provider.set_token_budget(100)
    with pytest.raises(EmbeddingError, match="allowance"):
        provider.embed(["metadata"])
    assert all(item[1] != "/api/embed" for item in calls)
    assert provider.requests == provider.input_tokens == 0
    provider.set_token_budget(1000)
    assert provider.embed(["metadata"])
    assert provider.input_tokens == 7
    provider.set_token_budget(0)
    with pytest.raises(EmbeddingError, match="allowance"):
        provider.embed(["metadata"])
    assert provider.requests == 1


@pytest.mark.parametrize("remote", [False, True])
def test_cached_index_model_is_reattested_before_query_embedding(transport, monkeypatch, remote):
    calls, original = transport
    provider = OllamaEmbeddingProvider("test-embed")
    provider.embed(["corpus metadata"])

    def retargeted(host, endpoint, payload, timeout):
        result = original(host, endpoint, payload, timeout)
        if endpoint == "/api/tags":
            return {"models": [{"name": "test-embed", "digest": "b" * 64, "remote": remote}]}
        return result

    monkeypatch.setattr(embeddings, "_request_json", retargeted)
    with pytest.raises(EmbeddingError, match="identity changed|Remote"):
        provider.embed(["query metadata"])
    assert len([item for item in calls if item[1] == "/api/embed"]) == 1
    assert provider.requests == 1
