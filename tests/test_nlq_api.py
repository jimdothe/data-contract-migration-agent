"""Application/security tests use tiny local fixtures, not generated benchmark data."""

from __future__ import annotations

import json
import sqlite3
import threading
import time

import pytest
from fastapi.testclient import TestClient

from dcma.nlq.agent import Decision
from dcma.nlq.api import create_app
from dcma.nlq.database import SQLiteDatabase

HEADERS = {"X-DCMA-Client": "1"}
SUBMISSION = {
    "request": {"database_id": "local_test", "question": "How many records are there?"},
    "strategy": "agent",
    "consent_to_model": True,
}


class FixtureProvider:
    input_tokens = 0
    output_tokens = 0

    def decide(self, messages, **kwargs):
        self.input_tokens += 100
        self.output_tokens += 20
        return Decision(
            action="finish",
            table=None,
            column=None,
            sql="SELECT count(*) FROM records",
            limit=None,
            explanation="Count the records.",
            assumptions=[],
        )


@pytest.fixture(autouse=True)
def isolate_local_provider_environment(monkeypatch):
    for variable in (
        "NLQ_PROVIDER",
        "OLLAMA_MODEL",
        "OLLAMA_HOST",
        "NLQ_RESPONSE_MODE",
        "OLLAMA_THINK",
        "NLQ_MAX_REQUEST_SECONDS",
    ):
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "registered.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE records (id INTEGER PRIMARY KEY, label TEXT)")
        connection.executemany("INSERT INTO records VALUES (?, ?)", [(1, "first"), (2, "second")])
    return SQLiteDatabase(path)


@pytest.fixture
def client(tmp_path, monkeypatch, database):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with TestClient(
        create_app(
            databases={"local_test": database},
            store_path=tmp_path / "jobs.sqlite3",
            provider_factory=FixtureProvider,
        )
    ) as client:
        yield client


def wait_for_job(client, job_id):
    for _ in range(100):
        job = client.get("/api/queries/" + job_id, headers=HEADERS).json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.01)
    raise AssertionError("Fixture query did not finish")


def test_end_to_end_query_schema_history_and_result(client, database):
    response = client.get("/api/databases", headers=HEADERS)
    assert response.status_code == 200
    assert response.json()["databases"] == [
        {"id": "local_test", "label": "local_test", "engine": "sqlite"}
    ]
    assert str(database.path) not in response.text
    schema = client.get("/api/databases/local_test/schema", headers=HEADERS).json()
    assert schema["tables"][0]["name"] == "records"
    assert schema["tables"][0]["columns"][0]["name"] == "id"
    response = client.post("/api/queries", headers=HEADERS, json=SUBMISSION)
    assert response.status_code == 202
    job = wait_for_job(client, response.json()["id"])
    assert job["status"] == "completed", job
    assert job["result"]["sql"] == "SELECT count(*) FROM records"
    assert job["result"]["execution"]["rows"] == [[2]]
    assert job["result"]["metrics"]["correctness_verified"] is False
    assert job["events"][-1]["kind"] == "completed"
    history = client.get("/api/history", headers=HEADERS).json()["queries"]
    assert history[0]["id"] == job["id"]
    assert "result" not in history[0]
    assert str(database.path) not in json.dumps(job)


def test_empty_config_has_honest_setup_and_no_provider_calls(tmp_path, monkeypatch):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with TestClient(create_app(store_path=tmp_path / "empty.sqlite")) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "BIRD SQL Agent" in response.text
        assert "No sample answers or synthetic records are loaded" in response.text
        assert "Executed does not mean verified correct" in response.text
        assert response.headers["cache-control"] == "no-store"
        assert "script-src 'self'" in response.headers["content-security-policy"]
        assert "'unsafe-inline'" not in response.headers["content-security-policy"]
        assert client.get("/assets/app.js").status_code == 200
        assert client.get("/assets/style.css").status_code == 200
        assert "innerHTML" not in client.get("/assets/app.js").text
        data = client.get("/api/databases", headers=HEADERS).json()
        assert data["databases"] == []
        assert data["llm_configured"] is False
        assert client.get("/health").json()["status"] == "ok"


def test_local_registry_relative_paths_labels_and_missing_config(tmp_path, monkeypatch, database):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "databases": [
                    {"id": "configured", "path": database.path.name, "label": "Registered fixture"}
                ]
            }
        )
    )
    with TestClient(create_app(config, store_path=tmp_path / "configured-jobs.sqlite")) as client:
        data = client.get("/api/databases", headers=HEADERS).json()
        assert data["databases"][0]["label"] == "Registered fixture"
        assert str(database.path) not in json.dumps(data)
    with TestClient(
        create_app(tmp_path / "missing-secret-name.json", store_path=tmp_path / "missing.sqlite")
    ) as client:
        data = client.get("/api/databases", headers=HEADERS).json()
        assert data["databases"] == []
        assert data["setup_error"]
        assert "missing-secret-name" not in json.dumps(data)


def test_invalid_registry_does_not_partially_register_or_leak(tmp_path, monkeypatch, database):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    config = tmp_path / "invalid.json"
    config.write_text(
        json.dumps(
            {
                "databases": [
                    {"id": "one", "path": str(database.path)},
                    {"id": "one", "path": "/private/missing"},
                ]
            }
        )
    )
    with TestClient(create_app(config, store_path=tmp_path / "jobs.sqlite")) as client:
        data = client.get("/api/databases", headers=HEADERS).json()
        assert data["databases"] == []
        assert data["setup_error"]
        assert "/private" not in json.dumps(data)


def test_security_headers_host_origin_and_auth(client):
    assert client.get("/api/databases").status_code == 403
    assert (
        client.get(
            "/api/databases", headers={**HEADERS, "Origin": "https://evil.example"}
        ).status_code
        == 403
    )
    assert (
        client.get("/api/databases", headers={**HEADERS, "Host": "evil.example"}).status_code == 400
    )
    assert client.get("/api/databases", headers={**HEADERS, "Origin": "null"}).status_code == 403
    assert (
        client.get("/api/databases", headers={**HEADERS, "Origin": "http://testserver"}).status_code
        == 200
    )
    assert (
        client.get("/api/databases", headers={**HEADERS, "Origin": "ftp://testserver"}).status_code
        == 403
    )


def test_token_is_required_but_never_stored(tmp_path, monkeypatch):
    monkeypatch.setenv("DCMA_TOKEN", "local-test-secret")
    with TestClient(create_app(databases={}, store_path=tmp_path / "token.sqlite")) as client:
        assert client.get("/api/history", headers=HEADERS).status_code == 401
        response = client.get(
            "/api/history", headers={**HEADERS, "Authorization": "Bearer local-test-secret"}
        )
        assert response.status_code == 200
        assert "local-test-secret" not in response.text


def test_requires_consent_and_does_not_accept_extra_reference_data(client):
    missing_consent = {**SUBMISSION, "consent_to_model": False}
    assert client.post("/api/queries", headers=HEADERS, json=missing_consent).status_code == 422
    injected = {**SUBMISSION, "reference_sql": "SELECT 42"}
    assert client.post("/api/queries", headers=HEADERS, json=injected).status_code == 422
    injected = {
        **SUBMISSION,
        "request": {**SUBMISSION["request"], "database_path": "/private/secret"},
    }
    assert client.post("/api/queries", headers=HEADERS, json=injected).status_code == 422
    assert client.get("/api/history", headers=HEADERS).json()["queries"] == []


def test_default_provider_requires_explicit_model_config(tmp_path, monkeypatch, database):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with TestClient(
        create_app(databases={"local_test": database}, store_path=tmp_path / "no-key.sqlite")
    ) as client:
        response = client.post("/api/queries", headers=HEADERS, json=SUBMISSION)
        assert response.status_code == 422
        assert "OPENAI_MODEL" in response.text


def test_local_provider_needs_no_openai_key_and_is_lazy(tmp_path, monkeypatch, database):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.setenv("NLQ_PROVIDER", "ollama")
    calls = []

    def local_factory(**kwargs):
        calls.append(kwargs)
        return FixtureProvider()

    monkeypatch.setattr("dcma.nlq.api.create_provider", local_factory)
    with TestClient(
        create_app(databases={"local_test": database}, store_path=tmp_path / "local.sqlite")
    ) as client:
        settings = client.get("/api/databases", headers=HEADERS).json()
        assert settings["llm_configured"] is True
        assert settings["model_settings"] == {
            "provider": "ollama",
            "model": "qwen3:8b",
            "local_endpoint": True,
            "configured": True,
            "configuration_error": None,
            "connectivity_checked": False,
            "response_mode": "decision",
            "think": False,
            "max_request_seconds": 45.0,
        }
        assert calls == []
        assert (
            client.post(
                "/api/queries", headers=HEADERS, json={**SUBMISSION, "consent_to_model": False}
            ).status_code
            == 422
        )
        assert calls == []
        response = client.post("/api/queries", headers=HEADERS, json=SUBMISSION)
        assert response.status_code == 202
        assert wait_for_job(client, response.json()["id"])["status"] == "completed"
        assert calls == [{"provider": "ollama", "model": "qwen3:8b"}]
        assert "Local Ollama configured" in client.get("/assets/app.js").text
        assert 'id="consent-text"' in client.get("/").text


def test_local_model_setting_is_explicit_and_host_errors_do_not_leak(
    tmp_path, monkeypatch, database
):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    monkeypatch.setenv("NLQ_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:4b")
    monkeypatch.setenv("OLLAMA_HOST", "http://user:secret@remote.example/private-key")
    with TestClient(
        create_app(databases={"local_test": database}, store_path=tmp_path / "bad-host.sqlite")
    ) as client:
        data = client.get("/api/databases", headers=HEADERS).json()
        assert data["llm_configured"] is False
        assert data["model_settings"]["model"] == "qwen3:4b"
        assert "secret" not in json.dumps(data)
        assert "remote.example" not in json.dumps(data)
        assert "private-key" not in json.dumps(data)
        response = client.post("/api/queries", headers=HEADERS, json=SUBMISSION)
        assert response.status_code == 422
        assert "loopback" in response.text
        assert "secret" not in response.text


def test_hosted_factory_retains_explicit_configuration(tmp_path, monkeypatch, database):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "configured-model")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    calls = []

    def hosted_factory(**kwargs):
        calls.append(kwargs)
        return FixtureProvider()

    monkeypatch.setattr("dcma.nlq.api.create_provider", hosted_factory)
    with TestClient(
        create_app(databases={"local_test": database}, store_path=tmp_path / "hosted.sqlite")
    ) as client:
        settings = client.get("/api/databases", headers=HEADERS).json()
        assert settings["model_settings"]["provider"] == "openai"
        assert settings["model_settings"]["local_endpoint"] is False
        assert "sk-test" not in json.dumps(settings)
        response = client.post("/api/queries", headers=HEADERS, json=SUBMISSION)
        assert wait_for_job(client, response.json()["id"])["status"] == "completed"
        assert calls == [{"provider": "openai", "model": "configured-model"}]


def test_invalid_provider_setting_is_sanitized(tmp_path, monkeypatch, database):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    monkeypatch.setenv("NLQ_PROVIDER", "secret-unrecognized-provider")
    with TestClient(
        create_app(databases={"local_test": database}, store_path=tmp_path / "bad-provider.sqlite")
    ) as client:
        data = client.get("/api/databases", headers=HEADERS).json()
        assert data["llm_configured"] is False
        assert "secret-unrecognized" not in json.dumps(data)
        assert client.post("/api/queries", headers=HEADERS, json=SUBMISSION).status_code == 422


def test_unknown_resources_and_oversized_body(client):
    assert client.get("/api/databases/missing/schema", headers=HEADERS).status_code == 404
    assert client.get("/api/queries/missing", headers=HEADERS).status_code == 404
    unknown = {**SUBMISSION, "request": {**SUBMISSION["request"], "database_id": "unregistered"}}
    assert client.post("/api/queries", headers=HEADERS, json=unknown).status_code == 404
    assert (
        client.post(
            "/api/queries",
            content="x" * 70000,
            headers={**HEADERS, "Content-Type": "application/json"},
        ).status_code
        == 413
    )
    assert client.get("/benchmarks/bird-mini-dev.json").status_code == 404


def test_provider_failures_are_sanitized_and_lazy(tmp_path, monkeypatch, database):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    called = []

    def broken_provider():
        called.append(True)
        raise RuntimeError("sk-private-key /private/database.sqlite")

    with TestClient(
        create_app(
            databases={"local_test": database},
            store_path=tmp_path / "failure.sqlite",
            provider_factory=broken_provider,
        )
    ) as client:
        assert called == []
        client.get("/api/databases", headers=HEADERS)
        assert called == []
        response = client.post("/api/queries", headers=HEADERS, json=SUBMISSION)
        job = wait_for_job(client, response.json()["id"])
        assert called == [True]
        assert job["status"] == "failed"
        assert "sk-private" not in json.dumps(job)
        assert "/private" not in json.dumps(job)


def test_database_inspection_errors_are_sanitized(tmp_path, monkeypatch):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)

    class BrokenDatabase:
        def list_tables(self):
            raise RuntimeError("/private/sensitive.sqlite password=secret")

    with TestClient(
        create_app(databases={"broken": BrokenDatabase()}, store_path=tmp_path / "schema.sqlite")
    ) as client:
        response = client.get("/api/databases/broken/schema", headers=HEADERS)
        assert response.status_code == 422
        assert "/private" not in response.text
        assert "password" not in response.text


def test_inflight_queue_is_bounded(tmp_path, monkeypatch, database):
    monkeypatch.delenv("DCMA_TOKEN", raising=False)
    release = threading.Event()

    class BlockingProvider(FixtureProvider):
        def decide(self, messages, **kwargs):
            assert release.wait(timeout=5)
            return super().decide(messages, **kwargs)

    with TestClient(
        create_app(
            databases={"local_test": database},
            store_path=tmp_path / "queue.sqlite",
            provider_factory=BlockingProvider,
        )
    ) as client:
        try:
            responses = [
                client.post("/api/queries", json=SUBMISSION, headers=HEADERS) for _ in range(4)
            ]
            assert all(response.status_code == 202 for response in responses)
            assert client.post("/api/queries", json=SUBMISSION, headers=HEADERS).status_code == 429
        finally:
            release.set()
        for response in responses:
            assert wait_for_job(client, response.json()["id"])["status"] == "completed"
