"""Provider protocol tests use fake transport only, never live model inference."""

from __future__ import annotations

import copy
import io
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from dcma.nlq import providers
from dcma.nlq.agent import Decision, ProviderError


def action():
    # A software protocol fixture, not a generated benchmark question or answer.
    return {
        "action": "abstain",
        "table": None,
        "column": None,
        "sql": None,
        "limit": None,
        "explanation": "No question supplied in this protocol fixture.",
        "assumptions": [],
    }


def completion(**overrides):
    return {
        "model": "unit-fixture:latest",
        "done": True,
        "done_reason": "stop",
        "message": {"role": "assistant", "content": json.dumps(action())},
        "prompt_eval_count": 20,
        "eval_count": 30,
        **overrides,
    }


def metadata_responses():
    return {
        "/api/version": {"version": "unit-test-version"},
        "/api/tags": {
            "models": [
                {
                    "name": "unit-fixture:latest",
                    "model": "unit-fixture:latest",
                    "digest": "a" * 64,
                    "details": {
                        "parameter_size": "8B",
                        "quantization_level": "Q4_K_M",
                        "family": "unit",
                    },
                }
            ]
        },
        "/api/show": {
            "capabilities": ["completion", "thinking"],
            "model_info": {"general.architecture": "unit", "unit.context_length": 40960},
            "details": {"parameter_size": "8B", "quantization_level": "Q4_K_M"},
            "modelfile": "/private/path-must-not-be-returned",
        },
        "/api/chat": completion(),
    }


@pytest.fixture
def transport(monkeypatch):
    values = metadata_responses()
    calls = []

    def fake(host, endpoint, payload, timeout):
        calls.append((host, endpoint, copy.deepcopy(payload), timeout))
        value = values[endpoint]
        if isinstance(value, Exception):
            raise value
        return copy.deepcopy(value)

    monkeypatch.setattr(providers, "_request_json", fake)
    return values, calls


@pytest.mark.parametrize(
    "host,expected",
    [
        ("http://localhost:11434", "http://127.0.0.1:11434"),
        ("http://127.0.0.1:11434/", "http://127.0.0.1:11434"),
        ("http://[::1]:11434", "http://[::1]:11434"),
        ("http://127.0.0.2", "http://127.0.0.2"),
    ],
)
def test_only_loopback_origins_are_canonicalized(host, expected):
    assert providers.validate_ollama_host(host) == expected


@pytest.mark.parametrize(
    "host",
    [
        "https://127.0.0.1:11434",
        "http://ollama.com",
        "http://192.168.1.5:11434",
        "http://127.0.0.1:11434/api/chat",
        "http://secret@localhost:11434",
        "http://localhost:11434?token=secret",
        "http://localhost:11434#secret",
        "localhost:11434",
        "http://localhost:0",
        "http://localhost:65536",
        "http://127.1:11434",
        "http://127.0.0.1:11434?",
        "http://localhost:11434/../",
        " http://localhost:11434",
        "http://localhost:11434\n",
        "http://localhost.evil.test:11434",
        "http://localhost\\@evil.test",
        "http://[::ffff:192.168.1.1]:11434",
        "http://:11434",
        None,
    ],
)
def test_remote_credentials_paths_and_ambiguous_hosts_are_rejected(host):
    with pytest.raises(ValueError, match="HTTP loopback") as error:
        providers.validate_ollama_host(host)
    assert "secret" not in str(error.value)


def test_factory_is_network_free_and_local_needs_no_openai_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    monkeypatch.setattr(providers, "_request_json", lambda *_: pytest.fail("No startup networking"))
    provider = providers.create_provider("ollama")
    assert isinstance(provider, providers.OllamaProvider)
    assert provider.model == "qwen3:8b"
    assert provider.host == "http://127.0.0.1:11434"
    assert provider.metadata["preflight_verified"] is False
    assert provider.provider_name == "ollama"
    with pytest.raises(ValueError):
        providers.create_provider("unknown")


def test_openai_factory_preserves_requested_model(monkeypatch):
    calls = []
    sentinel = object()
    monkeypatch.setattr(providers, "OpenAIProvider", lambda model: calls.append(model) or sentinel)
    assert providers.create_provider("openai", "explicit-model") is sentinel
    assert calls == ["explicit-model"]


def test_retrieval_action_is_exposed_only_by_explicit_native_opt_in(transport):
    values, calls = transport
    default = providers.ollama_decision_schema()
    assert "retrieve_context" not in {
        item["properties"]["action"]["const"] for item in default["anyOf"]
    }
    enabled = providers.ollama_decision_schema(require_plan=True, allow_retrieval=True)
    retrieval = next(
        item
        for item in enabled["anyOf"]
        if item["properties"]["action"]["const"] == "retrieve_context"
    )
    assert retrieval["properties"]["value"]["type"] == "string"
    assert retrieval["properties"]["limit"] == {"type": "integer", "minimum": 1, "maximum": 10}
    assert all(
        retrieval["properties"][key] == {"type": "null"}
        for key in ("table", "column", "sql", "plan")
    )
    values["/api/chat"]["message"]["content"] = json.dumps(
        {**action(), "action": "retrieve_context", "value": "matching metadata", "limit": 3}
    )
    provider = providers.create_provider(
        "ollama", "unit-fixture", allow_retrieval=True, require_plan=True
    )
    assert (
        provider.decide([], max_output_tokens=200, timeout_seconds=4).action == "retrieve_context"
    )
    assert calls[-1][2]["format"] == enabled
    assert provider.metadata["allow_retrieval"] is True


@pytest.mark.parametrize("value", [None, "yes", 1])
def test_retrieval_provider_flag_requires_boolean(value):
    with pytest.raises(TypeError):
        providers.create_provider("ollama", allow_retrieval=value)


def test_native_payload_counts_usage_once_and_caches_preflight(transport, monkeypatch):
    _, calls = transport
    monkeypatch.setenv("OPENAI_API_KEY", "never-send-this-test-secret")
    provider = providers.OllamaProvider("unit-fixture", host="http://localhost:11434")
    messages = [{"role": "user", "content": "Protocol fixture, no benchmark question"}]
    for _ in range(2):
        assert isinstance(
            provider.decide(messages, max_output_tokens=200, timeout_seconds=4), Decision
        )
    assert [call[1] for call in calls] == [
        "/api/version",
        "/api/tags",
        "/api/show",
        "/api/chat",
        "/api/chat",
    ]
    payload = calls[-1][2]
    assert payload["messages"] == messages
    assert payload["stream"] is False and payload["think"] is False
    assert payload["format"] == providers.ollama_decision_schema()
    assert payload["options"] == {
        "temperature": 0,
        "num_ctx": 40960,
        "num_predict": 200,
        "seed": 42,
    }
    assert payload["keep_alive"] == "10m"
    assert 0 < calls[-1][3] <= 4
    assert "never-send-this-test-secret" not in str(calls)
    assert provider.input_tokens == 40 and provider.output_tokens == 60
    assert provider.usage_unavailable_calls == 0
    assert provider.metadata["model_digest"] == "a" * 64
    assert "/private/path" not in str(provider.metadata)


def test_model_metadata_contains_only_safe_reproducibility_fields(transport):
    _, calls = transport
    result = providers.ollama_model_metadata("unit-fixture")
    assert result["model_digest"] == "a" * 64
    assert result["native_context_length"] == 40960
    assert result["quantization_level"] == "Q4_K_M"
    assert result["preflight_verified"] is True
    assert not any("host" in key or "template" in key or "modelfile" in key for key in result)
    assert all(call[2] is None or call[2] == {"model": "unit-fixture"} for call in calls)


def test_native_grammar_constrains_required_and_unused_arguments_per_action():
    grammar = providers.ollama_decision_schema()
    assert {variant["properties"]["action"]["const"] for variant in grammar["anyOf"]} == {
        "list_tables",
        "describe_table",
        "sample_values",
        "lookup_values",
        "execute_sql",
        "finish",
        "abstain",
    }
    expected_arguments = {
        "list_tables": set(),
        "describe_table": {"table"},
        "sample_values": {"table", "column", "limit"},
        "lookup_values": {"table", "column", "value", "limit"},
        "execute_sql": {"sql"},
        "finish": {"sql"},
        "abstain": set(),
    }
    for variant in grammar["anyOf"]:
        properties = variant["properties"]
        action_name = properties["action"]["const"]
        assert set(variant["required"]) == set(Decision.model_fields)
        assert variant["additionalProperties"] is False
        for argument in ("table", "column", "sql", "limit", "value"):
            if argument in expected_arguments[action_name]:
                assert properties[argument]["type"] == (
                    "integer" if argument == "limit" else "string"
                )
            else:
                assert properties[argument] == {"type": "null"}
        assert (
            properties["explanation"] == Decision.model_json_schema()["properties"]["explanation"]
        )
    sampler = next(
        v for v in grammar["anyOf"] if v["properties"]["action"]["const"] == "sample_values"
    )
    assert sampler["properties"]["limit"]["minimum"] == 1
    assert sampler["properties"]["limit"]["maximum"] == 10
    # A fresh independent schema is returned: caller edits cannot weaken later calls.
    grammar["anyOf"][0]["properties"]["sql"] = {"type": "string"}
    assert providers.ollama_decision_schema()["anyOf"][0]["properties"]["sql"] == {"type": "null"}


@pytest.mark.parametrize("part", ["/api/tags", "/api/show"])
def test_remote_model_rejected_before_any_question_is_sent(transport, part):
    values, calls = transport
    target = values[part]["models"][0] if part == "/api/tags" else values[part]
    target["remote_host"] = "https://unapproved.remote"
    provider = providers.OllamaProvider("unit-fixture")
    with pytest.raises(ProviderError, match="Remote"):
        provider.decide([], max_output_tokens=200, timeout_seconds=4)
    assert not any(call[1] == "/api/chat" for call in calls)


@pytest.mark.parametrize("mutation", ["missing", "digest", "context", "capability"])
def test_invalid_local_model_fails_preflight(transport, mutation):
    values, calls = transport
    if mutation == "missing":
        values["/api/tags"]["models"] = []
    elif mutation == "digest":
        values["/api/tags"]["models"][0]["digest"] = "unverifiable"
    elif mutation == "context":
        values["/api/show"]["model_info"]["unit.context_length"] = 8192
    elif mutation == "capability":
        values["/api/show"]["capabilities"] = ["embedding"]
    with pytest.raises(ProviderError):
        providers.OllamaProvider("unit-fixture").decide(
            [], max_output_tokens=200, timeout_seconds=4
        )
    assert not any(call[1] == "/api/chat" for call in calls)


@pytest.mark.parametrize(
    "changes",
    [
        {"done": False},
        {"done_reason": "length"},
        {"done_reason": "unload"},
        {"done_reason": None},
        {"message": {"role": "tool", "content": "{}"}},
        {"remote_model": "remote-alias"},
    ],
)
def test_incomplete_truncated_and_remote_responses_rejected_with_usage_retained(transport, changes):
    values, _ = transport
    values["/api/chat"].update(changes)
    provider = providers.OllamaProvider("unit-fixture")
    with pytest.raises(ProviderError):
        provider.decide([], max_output_tokens=200, timeout_seconds=4)
    assert provider.input_tokens == 20 and provider.output_tokens == 30


def test_malformed_action_is_sanitized_but_usage_retained(transport):
    values, _ = transport
    values["/api/chat"]["message"]["content"] = '{"secret":"must-not-leak"}'
    provider = providers.OllamaProvider("unit-fixture")
    with pytest.raises(ValueError, match="valid structured action") as error:
        provider.decide([], max_output_tokens=200, timeout_seconds=4)
    assert "must-not-leak" not in str(error.value)
    assert provider.output_tokens == 30


@pytest.mark.parametrize("count", [None, -1, True, 1.25, "20"])
def test_unavailable_usage_is_explicit_not_invented(transport, count):
    values, _ = transport
    values["/api/chat"]["prompt_eval_count"] = count
    provider = providers.OllamaProvider("unit-fixture")
    provider.decide([], max_output_tokens=200, timeout_seconds=4)
    assert provider.input_tokens == 0 and provider.output_tokens == 30
    assert provider.usage_unavailable_calls == 1


def test_transport_failure_has_no_hidden_retry(transport):
    values, calls = transport
    values["/api/chat"] = ProviderError("Sanitized transport failure")
    provider = providers.OllamaProvider("unit-fixture")
    with pytest.raises(ProviderError):
        provider.decide([], max_output_tokens=200, timeout_seconds=4)
    assert sum(call[1] == "/api/chat" for call in calls) == 1
    assert provider.usage_unavailable_calls == 1


def test_context_reservation_rejects_before_network(transport):
    _, calls = transport
    provider = providers.OllamaProvider("unit-fixture", num_ctx=1024)
    with pytest.raises(ValueError, match="context reservation"):
        provider.decide(
            [{"role": "user", "content": "x" * 2000}], max_output_tokens=200, timeout_seconds=4
        )
    assert calls == []


def test_wide_input_fits_without_counting_decoder_grammar_as_prompt(transport):
    _, calls = transport
    provider = providers.OllamaProvider("unit-fixture", num_ctx=40960)
    # A size-only protocol fixture, not new benchmark content. Match the maximum
    # observed baseline message size while keeping the full output allowance.
    messages = [{"role": "user", "content": "x" * 36500}]
    input_bytes = len(json.dumps(messages, ensure_ascii=False).encode())
    grammar_bytes = len(json.dumps(providers.ollama_decision_schema(), ensure_ascii=False).encode())
    assert input_bytes + 512 + 16 + 2400 <= 40960
    assert input_bytes + grammar_bytes + 512 + 2400 > 40960
    result = provider.decide(messages, max_output_tokens=2400, timeout_seconds=4)
    assert result.action == "abstain"
    assert calls[-1][2]["messages"] == messages  # No truncation or schema injected into prompt.
    assert calls[-1][2]["options"]["num_predict"] == 2400


def test_context_guard_counts_multibyte_input_not_only_characters(transport):
    _, calls = transport
    provider = providers.OllamaProvider("unit-fixture", num_ctx=4096)
    with pytest.raises(ValueError, match="context reservation"):
        provider.decide(
            [{"role": "user", "content": "界" * 1200}], max_output_tokens=200, timeout_seconds=4
        )
    assert calls == []


@pytest.mark.parametrize("model", ["qwen:cloud", "qwen:8b-cloud", "", " qwen:8b", "qwen\n8b"])
def test_cloud_or_invalid_model_names_rejected(model):
    with pytest.raises(ValueError):
        providers.OllamaProvider(model)


@contextmanager
def fake_server(payloads, *, redirect=False):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.respond(None)

        def do_POST(self):
            self.respond(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

        def respond(self, body):
            calls.append((self.path, body, dict(self.headers)))
            if redirect:
                self.send_response(302)
                self.send_header("Location", "http://unapproved.remote/secret")
                self.end_headers()
                return
            value = payloads[self.path]
            raw = value if isinstance(value, bytes) else json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", calls
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_real_http_protocol_ignores_proxy_env_and_never_sends_credentials(monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://unapproved.remote:9999")
    monkeypatch.setenv("ALL_PROXY", "http://unapproved.remote:9999")
    monkeypatch.setenv("OPENAI_API_KEY", "must-never-be-sent")
    monkeypatch.setenv("NO_PROXY", "")
    with fake_server(metadata_responses()) as (host, calls):
        provider = providers.OllamaProvider("unit-fixture", host=host)
        assert provider.decide([], max_output_tokens=200, timeout_seconds=4).action == "abstain"
    assert len(calls) == 4
    assert "must-never-be-sent" not in str(calls)
    assert not any("Authorization" in headers for _, _, headers in calls)


def test_http_redirects_are_not_followed():
    with fake_server({}, redirect=True) as (host, calls), pytest.raises(ProviderError) as error:
        providers._request_json(host, "/api/version", None, 2)
    assert len(calls) == 1
    assert "unapproved.remote" not in str(error.value)


@pytest.mark.parametrize("body", [b"not-json secret", b"[]", b'{"error":"private secret"}'])
def test_bad_http_response_is_sanitized(body):
    with fake_server({"/api/version": body}) as (host, _), pytest.raises(ProviderError) as error:
        providers._request_json(host, "/api/version", None, 2)
    assert "secret" not in str(error.value)


def test_response_body_limit_is_enforced(monkeypatch):
    class Response(io.BytesIO):
        status = 200

    class Opener:
        def open(self, request, timeout):
            assert timeout == 2
            assert request.method == "GET"
            return Response(b"x" * 200)

    monkeypatch.setattr(providers, "_MAX_RESPONSE_BYTES", 100)
    monkeypatch.setattr(providers, "build_opener", lambda *_: Opener())
    with pytest.raises(ProviderError):
        providers._request_json("http://127.0.0.1", "/api/version", None, 2)


def test_observed_prompt_counts_allow_append_only_history_without_byte_recharge(transport):
    values, calls = transport
    values["/api/chat"]["prompt_eval_count"] = 1000
    provider = providers.OllamaProvider("unit-fixture")
    prefix = [{"role": "user", "content": "x" * 36000}]
    provider.decide(prefix, max_output_tokens=200, timeout_seconds=4)
    extended = prefix + [{"role": "assistant", "content": "y" * 8000}]
    assert provider.estimate_input_tokens(extended) < 11000
    provider.decide(extended, max_output_tokens=2400, timeout_seconds=4)
    assert calls[-1][2]["messages"] == extended  # No discarded history.
    assert provider.input_tokens == 2000


def test_changed_prefix_does_not_reuse_a_stale_prompt_count(transport):
    values, calls = transport
    values["/api/chat"]["prompt_eval_count"] = 1000
    provider = providers.OllamaProvider("unit-fixture")
    prefix = [{"role": "user", "content": "x" * 35000}]
    provider.decide(prefix, max_output_tokens=200, timeout_seconds=4)
    prefix[0]["content"] += "edited"
    changed = prefix + [{"role": "assistant", "content": "y" * 8000}]
    with pytest.raises(ValueError, match="context reservation"):
        provider.decide(changed, max_output_tokens=200, timeout_seconds=4)
    assert len([c for c in calls if c[1] == "/api/chat"]) == 1


def test_cached_prompt_tokens_are_still_fully_counted(transport):
    values, _ = transport
    values["/api/chat"].update(prompt_eval_count=1000, prompt_eval_cached_count=950)
    provider = providers.OllamaProvider("unit-fixture")
    messages = [{"role": "user", "content": "fixture"}]
    provider.decide(messages, max_output_tokens=200, timeout_seconds=4)
    assert provider.input_tokens == 1000
    assert provider.estimate_input_tokens(messages) >= 1000


def test_output_cap_is_reported_distinctly_with_known_usage(transport):
    values, _ = transport
    values["/api/chat"]["done_reason"] = "length"
    provider = providers.OllamaProvider("unit-fixture")
    with pytest.raises(providers.LocalResponseError) as error:
        provider.decide([], max_output_tokens=200, timeout_seconds=4)
    assert error.value.code == "OUTPUT_TRUNCATED"
    assert provider.output_tokens == 30
    assert provider.usage_unavailable_calls == 0


def test_reasoning_experiment_parameters_are_explicit_and_thoughts_not_returned(transport):
    values, calls = transport
    values["/api/chat"]["message"]["thinking"] = "private reasoning fixture"
    provider = providers.create_provider(
        "ollama", "unit-fixture", think=True, temperature=0.6, top_p=0.95, top_k=20
    )
    decision = provider.decide([], max_output_tokens=200, timeout_seconds=4)
    payload = calls[-1][2]
    assert payload["think"] is True
    assert payload["options"]["temperature"] == 0.6
    assert payload["options"]["top_p"] == 0.95
    assert payload["options"]["top_k"] == 20
    assert provider.metadata["think"] is True
    assert "private reasoning" not in decision.model_dump_json()
    assert "private reasoning" not in str(provider.metadata)


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": float("nan")},
        {"temperature": -1},
        {"temperature": True},
        {"top_p": 0},
        {"top_p": 1.1},
        {"top_p": True},
        {"top_k": True},
        {"top_k": 0},
        {"require_plan": "yes"},
    ],
)
def test_invalid_generation_parameters_fail_without_a_request(transport, options):
    _, calls = transport
    with pytest.raises((ValueError, TypeError)):
        providers.OllamaProvider("unit-fixture", **options)
    assert calls == []


def test_grounded_native_grammar_requires_plan_and_resolves_its_definition():
    grammar = providers.ollama_decision_schema(require_plan=True)
    assert "SQLPlan" in grammar["$defs"]
    finish = next(v for v in grammar["anyOf"] if v["properties"]["action"]["const"] == "finish")
    assert finish["properties"]["plan"] == {"$ref": "#/$defs/SQLPlan"}
    for variant in grammar["anyOf"]:
        if variant is not finish:
            assert variant["properties"]["plan"] == {"type": "null"}


def test_hosted_provider_does_not_silently_accept_local_sampling_controls(monkeypatch):
    monkeypatch.setattr(providers, "OpenAIProvider", lambda *_: pytest.fail("Must validate first"))
    with pytest.raises(ValueError, match="local provider"):
        providers.create_provider("openai", "fixture", think=True)
